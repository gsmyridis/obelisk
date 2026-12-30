//! Parsing helpers on top of Pliron's parser combinators.

use pliron::{
    combine::{self, Parser, eof},
    context::Context,
    identifier::Identifier,
    input_error,
    irfmt::parsers::location,
    location::Location,
    parsable::{IntoParseResult, Parsable, StateStream},
};

/// Parses a `Parsable` value from `input`, requiring the entire string to be consumed.
pub fn parse_from_str<P>(ctx: &mut Context, input: &str) -> pliron::result::Result<P::Parsed>
where
    P: Parsable<Arg = ()>,
{
    pliron::parsable::parse_from_str(P::parser(()).and(eof()), ctx, input).map(|(p, _)| p)
}

/// Parses one word of a closed set, such as a dtype, and turns it into a value with `lookup`.
/// `expected` describes the legal words, for the error message on any other word.
///
/// The whole word is read before it is looked up. Trying the keywords one by one would need
/// backtracking, because some share a prefix (`f8E4M3FN` and `f8E5M2`) and a parser that fails
/// after consuming input does not let the next alternative run.
pub fn keyword_parser<'a, T: 'a>(
    expected: &'static str,
    lookup: fn(&str) -> Option<T>,
) -> impl Parser<StateStream<'a>, Output = T> {
    location()
        .and(Identifier::parser(()))
        .then(move |(loc, word): (Location, Identifier)| {
            combine::parser(move |_: &mut StateStream<'a>| {
                lookup(word.as_ref())
                    .ok_or_else(|| input_error!(loc.clone(), "expected {expected}, got `{word}`"))
                    .into_parse_result()
            })
        })
}

/// Declares an enum with one word per variant, and the functions that map between the two. The
/// words are written once, so the two directions cannot disagree.
///
/// With `parse as "<what is expected>"`, the words are also how the enum is printed and parsed in
/// the textual IR.
///
/// ```text
/// keyword_enum! {
///     /// How a reduction combines elements.
///     pub enum Combiner {
///         /// Sum. Starts from 0.
///         Add = "add",
///     }
///     /// The keyword of this combiner in the textual IR.
///     keyword;
///     from_keyword;
///     parse as "a combiner";
/// }
/// ```
#[macro_export]
macro_rules! keyword_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident = $word:literal),* $(,)?
        }
        $(#[$to_meta:meta])*
        $to_word:ident;
        $from_word:ident;
        $(parse as $expected:literal;)?
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $($(#[$variant_meta])* $variant),*
        }

        impl $name {
            $(#[$to_meta])*
            pub const fn $to_word(self) -> &'static str {
                match self {
                    $(Self::$variant => $word),*
                }
            }

            #[doc = concat!("Inverse of [`", stringify!($to_word), "`](Self::", stringify!($to_word), ").")]
            pub fn $from_word(word: &str) -> Option<Self> {
                match word {
                    $($word => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }

        $(
            impl ::std::fmt::Display for $name {
                fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                    f.write_str(self.$to_word())
                }
            }

            ::pliron::impl_printable_for_display!($name);

            impl ::pliron::parsable::Parsable for $name {
                type Arg = ();
                type Parsed = Self;

                fn parse<'a>(
                    state_stream: &mut ::pliron::parsable::StateStream<'a>,
                    _arg: (),
                ) -> ::pliron::parsable::ParseResult<'a, Self> {
                    use ::pliron::combine::Parser as _;
                    $crate::parse::keyword_parser($expected, Self::$from_word)
                        .parse_stream(state_stream)
                        .into()
                }
            }
        )?
    };
}
