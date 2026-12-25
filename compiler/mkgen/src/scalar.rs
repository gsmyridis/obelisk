//! Builds [`ScalarProgram`]s from SSA elementwise ops.

use std::collections::HashMap;

use common::DType;
use pliron::value::Value;

use crate::plan::{ExprId, ScalarExpr, ScalarKind, ScalarProgram};

/// The elementwise ops of one scope, keyed by the SSA value each one defines.
#[derive(Default)]
pub struct ScalarBuilder {
    exprs: Vec<ScalarExpr>,
    ids: HashMap<Value, ExprId>,
}

impl ScalarBuilder {
    pub fn define(&mut self, value: Value, kind: ScalarKind, dtype: DType) {
        self.ids.insert(value, self.exprs.len());
        self.exprs.push(ScalarExpr { kind, dtype });
    }

    /// Makes `value` another name for `of`. Returns `None` if `of` is unknown.
    pub fn alias(&mut self, value: Value, of: Value) -> Option<()> {
        let id = self.get(of)?;
        self.ids.insert(value, id);
        Some(())
    }

    pub fn get(&self, value: Value) -> Option<ExprId> {
        self.ids.get(&value).copied()
    }

    /// The program computing `value`, without the ops it does not depend on.
    pub fn program(&self, value: Value) -> Option<ScalarProgram> {
        let root = self.get(value)?;
        let mut live = vec![false; self.exprs.len()];
        live[root] = true;
        for id in (0..=root).rev() {
            if live[id] {
                match self.exprs[id].kind {
                    ScalarKind::Input(_) | ScalarKind::Const(_) => {}
                    ScalarKind::Cast(x)
                    | ScalarKind::Relu(x)
                    | ScalarKind::Silu(x)
                    | ScalarKind::Rsqrt(x) => live[x] = true,
                    ScalarKind::Add(x, y) | ScalarKind::Mul(x, y) => {
                        live[x] = true;
                        live[y] = true;
                    }
                }
            }
        }
        let mut new_id = vec![usize::MAX; self.exprs.len()];
        let mut exprs = Vec::new();
        for id in (0..=root).filter(|&id| live[id]) {
            let re = |x: ExprId| new_id[x];
            let kind = match self.exprs[id].kind {
                k @ (ScalarKind::Input(_) | ScalarKind::Const(_)) => k,
                ScalarKind::Cast(x) => ScalarKind::Cast(re(x)),
                ScalarKind::Relu(x) => ScalarKind::Relu(re(x)),
                ScalarKind::Silu(x) => ScalarKind::Silu(re(x)),
                ScalarKind::Rsqrt(x) => ScalarKind::Rsqrt(re(x)),
                ScalarKind::Add(x, y) => ScalarKind::Add(re(x), re(y)),
                ScalarKind::Mul(x, y) => ScalarKind::Mul(re(x), re(y)),
            };
            new_id[id] = exprs.len();
            exprs.push(ScalarExpr {
                kind,
                dtype: self.exprs[id].dtype,
            });
        }
        Some(ScalarProgram {
            result: exprs.len() - 1,
            exprs,
        })
    }
}
