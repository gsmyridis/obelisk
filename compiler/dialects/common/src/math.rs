//! Integer arithmetic for tile and event counts.
//!
//! Everything is `i128`, so a product of two `i64` sizes cannot overflow.

/// Least common multiple of two positive integers.
pub const fn lcm(a: i128, b: i128) -> i128 {
    (a / gcd(a, b)) * b
}

/// Ceiling division `ceil(num / den)` for positive integers.
pub const fn ceil_div(num: i128, den: i128) -> i128 {
    (num + den - 1) / den
}

/// Greatest common divisor, by Euclid's algorithm.
const fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
