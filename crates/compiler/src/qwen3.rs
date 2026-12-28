//! The Qwen3 model, written as a graph.
//!
//! This is `engine::model` again, step for step; read that first for what the
//! steps mean. The names of weights and results are the same too.

use engine::config::Config;

use crate::graph::{Graph, Size, Tensor};
use crate::scalar::Unary;

/// The name of the output with a score for every possible next token.
pub const LOGITS: &str = "lm_head";
/// Inputs that change with every token: how far RoPE turns, see [`rope_inputs`].
pub const ROPE_COS: &str = "rope.cos";
pub const ROPE_SIN: &str = "rope.sin";

/// Builds the graph that runs one token through the model.
///
/// `capacity` is the longest text it can handle. With `probe`, every result
/// that the test rig compares becomes an output. That keeps many of them from
/// being fused away, so a model for real use should do without.
pub fn graph(config: &Config, capacity: usize, probe: bool) -> Graph {
    let mut model = Builder {
        graph: Graph::new(capacity),
        config,
        probe,
    };
    model.build();
    model.graph
}

/// The values of [`ROPE_COS`] and [`ROPE_SIN`] for one position, given the
/// cosine and sine for each pair of entries.
pub fn rope_inputs(cos: &[f32], sin: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let minus_sin = sin.iter().map(|sin| -sin);
    (cos.to_vec(), minus_sin.chain(sin.iter().copied()).collect())
}

struct Builder<'a> {
    graph: Graph,
    config: &'a Config,
    probe: bool,
}

impl Builder<'_> {
    fn build(&mut self) {
        let config = self.config;
        let table = [config.vocab_size, config.hidden_size];
        let embed = self.weight("model.embed_tokens", &table);
        let mut hidden = self.graph.token_row(embed);
        self.report("model.embed_tokens", hidden);
        for index in 0..config.layers {
            hidden = self.layer(&format!("model.layers.{index}"), hidden);
        }
        let hidden = self.rms_norm("model.norm", hidden);
        self.report("model.norm", hidden);

        let head = if config.tied_embeddings {
            embed
        } else {
            self.weight("lm_head", &table)
        };
        let logits = self.table_times_vector(head, hidden);
        self.graph.output(LOGITS, logits);
    }

    fn layer(&mut self, name: &str, hidden: Tensor) -> Tensor {
        let normed = self.rms_norm(&format!("{name}.input_layernorm"), hidden);
        self.report(&format!("{name}.input_layernorm"), normed);
        let found = self.attention(&format!("{name}.self_attn"), normed);
        let hidden = self.graph.add(hidden, found);

        let normed = self.rms_norm(&format!("{name}.post_attention_layernorm"), hidden);
        self.report(&format!("{name}.post_attention_layernorm"), normed);
        let thought = self.feed_forward(&format!("{name}.mlp"), normed);
        let hidden = self.graph.add(hidden, thought);
        self.report(name, hidden);
        hidden
    }

    fn attention(&mut self, name: &str, x: Tensor) -> Tensor {
        let dim = self.config.head_dim;
        let kv_heads = self.config.kv_heads;
        // Neighbouring query heads share one key/value head.
        let group = self.config.heads / kv_heads;

        // Queries are [kv head, query head in its group, entry]; keys and
        // values are [kv head, entry].
        let queries = self.linear(&format!("{name}.q_proj"), x, self.config.heads * dim);
        let queries = self.graph.split(queries, 0, dim);
        let queries = self.rms_norm(&format!("{name}.q_norm"), queries);
        self.report(&format!("{name}.q_norm"), queries);
        let queries = self.graph.split(queries, 0, group);

        let keys = self.linear(&format!("{name}.k_proj"), x, kv_heads * dim);
        let keys = self.graph.split(keys, 0, dim);
        let keys = self.rms_norm(&format!("{name}.k_norm"), keys);
        self.report(&format!("{name}.k_norm"), keys);

        let values = self.linear(&format!("{name}.v_proj"), x, kv_heads * dim);
        self.report(&format!("{name}.v_proj"), values);
        let values = self.graph.split(values, 0, dim);

        let queries = self.rotate(queries);
        let keys = self.rotate(keys);

        // From here on there is one row per token so far.
        let keys = self.graph.remember(&format!("{name}.keys"), keys);
        let values = self.graph.remember(&format!("{name}.values"), values);

        // scores[kv head, group, token] = queries · keys of that token
        let keys = self.graph.permute(keys, &[1, 0, 2]);
        let keys = self.graph.expand(keys, 1, Size::Fixed(group));
        let queries = self.graph.expand(queries, 2, Size::Len);
        let products = self.graph.multiply(queries, keys);
        let scores = self.graph.sum(products);
        let scores = self.graph.multiply_by(scores, 1.0 / (dim as f32).sqrt());
        let shares = self.softmax(scores);

        // output[kv head, group, entry] = shares · values of all tokens
        let values = self.graph.permute(values, &[1, 2, 0]);
        let values = self.graph.expand(values, 1, Size::Fixed(group));
        let shares = self.graph.expand(shares, 2, Size::Fixed(dim));
        let products = self.graph.multiply(shares, values);
        let output = self.graph.sum(products);

        let output = self.graph.merge(output, 0);
        let output = self.graph.merge(output, 0);
        let output = self.linear(&format!("{name}.o_proj"), output, self.config.hidden_size);
        self.report(&format!("{name}.o_proj"), output);
        output
    }

    fn feed_forward(&mut self, name: &str, x: Tensor) -> Tensor {
        let wide = self.config.intermediate_size;
        let gate = self.linear(&format!("{name}.gate_proj"), x, wide);
        let gate = self.silu(gate);
        let up = self.linear(&format!("{name}.up_proj"), x, wide);
        let gated = self.graph.multiply(gate, up);
        let output = self.linear(&format!("{name}.down_proj"), gated, self.config.hidden_size);
        self.report(&format!("{name}.down_proj"), output);
        output
    }

    /// RoPE, on the last axis: `x * cos + (x with its halves swapped) * sin`,
    /// where the sine counts as negative for the first half.
    fn rotate(&mut self, x: Tensor) -> Tensor {
        let half = self.config.head_dim / 2;
        let halves_axis = self.graph.shape(x).len() - 1;
        let x = self.graph.split(x, halves_axis, half);
        let swapped = self.graph.flip(x, halves_axis);

        let cos = self.graph.input(ROPE_COS, &[half]);
        let sin = self.graph.input(ROPE_SIN, &[2, half]);
        let cos = self.stretch(cos, x);
        let sin = self.stretch(sin, x);
        let kept = self.graph.multiply(x, cos);
        let turned = self.graph.multiply(swapped, sin);
        let rotated = self.graph.add(kept, turned);
        self.graph.merge(rotated, halves_axis)
    }

    /// Softmax over the last axis.
    fn softmax(&mut self, scores: Tensor) -> Tensor {
        let largest = self.graph.largest(scores);
        let largest = self.repeat_last(largest, scores);
        let difference = self.graph.subtract(scores, largest);
        let powers = self.graph.exp(difference);
        let total = self.graph.sum(powers);
        let total = self.repeat_last(total, powers);
        self.graph.divide(powers, total)
    }

    fn silu(&mut self, x: Tensor) -> Tensor {
        let shape = self.graph.shape(x).to_vec();
        let minus_x = self.graph.negate(x);
        let power = self.graph.exp(minus_x);
        let one = self.graph.constant(1.0, &shape);
        let divisor = self.graph.add(one, power);
        self.graph.divide(x, divisor)
    }

    /// RMSNorm over the last axis, with the weight called `name`.
    fn rms_norm(&mut self, name: &str, x: Tensor) -> Tensor {
        let shape = self.graph.shape(x).to_vec();
        let (last, rest) = shape.split_last().expect("an axis to normalise");
        let width = last.at(self.graph.capacity);

        let squares = self.graph.multiply(x, x);
        let sum = self.graph.sum(squares);
        let width_everywhere = self.graph.constant(width as f32, rest);
        let mean = self.graph.divide(sum, width_everywhere);
        let eps = self.graph.constant(self.config.norm_eps, rest);
        let mean = self.graph.add(mean, eps);
        let size = self.graph.unary(Unary::SquareRoot, mean);
        let one = self.graph.constant(1.0, rest);
        let scale = self.graph.divide(one, size);
        let scale = self.repeat_last(scale, x);

        let weight = self.weight(name, &[width]);
        let weight = self.stretch(weight, x);
        let scaled = self.graph.multiply(x, scale);
        self.graph.multiply(scaled, weight)
    }

    /// Multiplies the table called `name`, which has `rows` rows, by `x`.
    fn linear(&mut self, name: &str, x: Tensor, rows: usize) -> Tensor {
        let columns = self.graph.shape(x)[0].at(self.graph.capacity);
        let table = self.weight(name, &[rows, columns]);
        self.table_times_vector(table, x)
    }

    fn table_times_vector(&mut self, table: Tensor, x: Tensor) -> Tensor {
        let x = self.stretch(x, table);
        let products = self.graph.multiply(table, x);
        self.graph.sum(products)
    }

    fn weight(&mut self, name: &str, shape: &[usize]) -> Tensor {
        self.graph.input(&format!("{name}.weight"), shape)
    }

    /// Repeats `x` along new axes in front, until it has the shape of `like`.
    fn stretch(&mut self, mut x: Tensor, like: Tensor) -> Tensor {
        let missing = self.graph.shape(like).len() - self.graph.shape(x).len();
        for axis in (0..missing).rev() {
            let size = self.graph.shape(like)[axis];
            x = self.graph.expand(x, 0, size);
        }
        x
    }

    /// Repeats `x` along a new last axis, to get the shape of `like`.
    fn repeat_last(&mut self, x: Tensor, like: Tensor) -> Tensor {
        let axis = self.graph.shape(x).len();
        let size = self.graph.shape(like)[axis];
        self.graph.expand(x, axis, size)
    }

    fn report(&mut self, name: &str, tensor: Tensor) {
        if self.probe {
            self.graph.output(name, tensor);
        }
    }
}
