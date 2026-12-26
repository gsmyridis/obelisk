//! The text form of `mkg.graph`, which follows that of `builtin.func`:
//!
//! ```text
//! mkg.graph @name: <signature> [attributes] { <body> }
//! ```
//!
//! The symbol name and the signature are attributes, but they are written in the header, so the
//! attribute dictionary leaves them out. That is why the format is not generated.

use pliron::{
    attribute::AttributeDict,
    builtin::{
        attributes::TypeAttr,
        op_interfaces::{ATTR_KEY_SYM_NAME, NResultsVerifyErr, SymbolOpInterface},
    },
    combine::{Parser, optional, token},
    context::Context,
    identifier::Identifier,
    input_err,
    irfmt::{
        parsers::{spaced, type_parser},
        printers::op::{region, typed_symb_op_header},
    },
    location::Location,
    op::{Op, OpObj},
    operation::Operation,
    parsable::{Parsable, ParseResult, StateStream, StreamLocation},
    printable::{self, Printable, indented_nl},
    region::Region,
};

use super::{GraphOp, graph_op_attr_names::ATTR_KEY_MKG_GRAPH_TYPE};

impl Printable for GraphOp {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        typed_symb_op_header(self).fmt(ctx, state, f)?;
        write!(f, " ")?;
        let mut other_attributes = self.op.deref(ctx).attributes.clone_skip_outlined(ctx);
        other_attributes
            .0
            .retain(|key, _| key != &ATTR_KEY_MKG_GRAPH_TYPE && key != &ATTR_KEY_SYM_NAME);
        if !other_attributes.0.is_empty() {
            let _indent = state.indent();
            write!(f, "{}", indented_nl(state))?;
            other_attributes.fmt(ctx, state, f)?;
        }
        region(self).fmt(ctx, state, f)
    }
}

impl Parsable for GraphOp {
    type Arg = Vec<(Identifier, Location)>;
    type Parsed = OpObj;

    fn parse<'a>(
        state_stream: &mut StateStream<'a>,
        results: Self::Arg,
    ) -> ParseResult<'a, Self::Parsed> {
        if !results.is_empty() {
            input_err!(state_stream.loc(), NResultsVerifyErr(0, results.len()))?
        }

        let op = Operation::new(
            state_stream.state.ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            0,
        );

        let mut parser = (
            spaced(token('@').with(Identifier::parser(()))).skip(spaced(token(':'))),
            spaced(type_parser()),
            spaced(optional(AttributeDict::parser(()))),
            spaced(Region::parser(op)),
        );

        parser
            .parse_stream(state_stream)
            .map(|(name, signature, attributes, _region)| -> OpObj {
                let ctx = &mut state_stream.state.ctx;
                op.deref_mut(ctx).attributes = attributes.unwrap_or_default();
                let graph = Self { op };
                graph.set_symbol_name(ctx, name);
                graph.set_attr_mkg_graph_type(ctx, TypeAttr::new(signature));
                OpObj::new(graph)
            })
            .into()
    }
}
