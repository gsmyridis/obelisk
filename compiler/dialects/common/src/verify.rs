use std::cell::Ref;

use pliron::{
    context::Context, location::Location, operation::Operation, verify_err, verify_error,
};

use crate::r#type::TypeExt;

pub fn get_single_result<'a, T: TypeExt>(
    operation: &Operation,
    ctx: &'a Context,
    loc: &Location,
) -> pliron::result::Result<Ref<'a, T>> {
    let n_results = operation.get_num_results();
    if n_results != 1 {
        return verify_err!(loc.clone(), "op must have 1 result; found {n_results}");
    }
    T::of_value(ctx, operation.get_result(0)).map_err(|e| verify_error!(loc.clone(), e))
}
