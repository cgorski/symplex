// `syms!` as it expands once `Context::symbol` returns a `Symbol`: the
// expansion of today's macro with the temporary `symbol_typed` in place of
// `symbol`.  Included by the cases that port a `syms!` line.
macro_rules! syms {
    ($ctx:expr; $($name:ident),+ $(,)?) => {
        $(
            let $name = $ctx.symbol_typed(stringify!($name));
        )+
    };
}
