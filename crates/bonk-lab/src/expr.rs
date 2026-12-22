//! The small language of an experiment's numbers and measures:
//! `x(mug) - 0.6`, `moved(mug) > 0.05`, `first(drop(mug) > 0.1)`.
//!
//! Things are named by label (`mug`), by label and id when there are several
//! (`mug#4`), or in quotes (`'coffee mug'`). True is 1, false is 0.

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    /// A value, or a thing where a function asks for one.
    Name(String),
    Call(String, Vec<Expr>),
    /// Over the whole run: the `usize` numbers it among its measure's.
    Over(Over, Box<Expr>, usize),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(Op, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Over {
    /// Largest value so far.
    Most,
    Least,
    /// When it first held, seconds; never: not a number.
    First,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Less,
    More,
    AtMost,
    AtLeast,
    And,
    Or,
}

/// What an expression may ask about.
pub trait World {
    fn value(&self, name: &str) -> Option<f64>;
    fn call(&self, function: &str, args: &[Arg]) -> Result<f64, String>;
    fn over(&self, _index: usize) -> Result<f64, String> {
        Err("most, least and first belong in a measure".into())
    }
}

/// An argument: a thing's name, or a number.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    Thing(String),
    Num(f64),
}

impl Expr {
    /// Yes-or-no: its average is a chance.
    pub fn is_yes_no(&self) -> bool {
        match self {
            Expr::Not(_) => true,
            Expr::Bin(op, ..) => !matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Div),
            Expr::Over(Over::Most | Over::Least, inner, _) => inner.is_yes_no(),
            _ => false,
        }
    }

    /// What its number is in; empty when that is not plain.
    pub fn unit(&self) -> &'static str {
        match self {
            Expr::Over(Over::First, ..) => "s",
            Expr::Over(_, a, _) | Expr::Neg(a) => a.unit(),
            Expr::Call(f, args) => match f.as_str() {
                "x" | "y" | "z" | "moved" | "drop" | "nearest" | "distance" | "height_at" => "m",
                "tilt" => "°",
                "speed" => "m/s",
                "abs" => args.first().map_or("", Expr::unit),
                _ => "",
            },
            Expr::Bin(Op::Add | Op::Sub, a, b) => match (a.unit(), b.unit()) {
                (a, "") => a,
                ("", b) => b,
                (a, b) if a == b => a,
                _ => "",
            },
            _ => "",
        }
    }

    /// Every part, this one included.
    pub fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Expr)) {
        f(self);
        match self {
            Expr::Num(_) | Expr::Name(_) => {}
            Expr::Call(_, args) => args.iter().for_each(|a| a.walk(f)),
            Expr::Over(_, a, _) | Expr::Neg(a) | Expr::Not(a) => a.walk(f),
            Expr::Bin(_, a, b) => {
                a.walk(f);
                b.walk(f);
            }
        }
    }

    pub fn eval(&self, w: &dyn World) -> Result<f64, String> {
        let yes = |b: bool| if b { 1.0 } else { 0.0 };
        Ok(match self {
            Expr::Num(v) => *v,
            Expr::Name(n) => w
                .value(n)
                .ok_or_else(|| format!("{n:?} is not one of this experiment's values"))?,
            Expr::Over(_, _, i) => w.over(*i)?,
            Expr::Neg(a) => -a.eval(w)?,
            Expr::Not(a) => yes(a.eval(w)? == 0.0),
            Expr::Bin(op, a, b) => {
                let (a, b) = (a.eval(w)?, b.eval(w)?);
                match op {
                    Op::Add => a + b,
                    Op::Sub => a - b,
                    Op::Mul => a * b,
                    Op::Div => a / b,
                    Op::Less => yes(a < b),
                    Op::More => yes(a > b),
                    Op::AtMost => yes(a <= b),
                    Op::AtLeast => yes(a >= b),
                    Op::And => yes(a != 0.0 && b != 0.0),
                    Op::Or => yes(a != 0.0 || b != 0.0),
                }
            }
            Expr::Call(f, args) => {
                let number = |i: usize| -> Result<f64, String> {
                    args.get(i)
                        .filter(|_| args.len() == 1)
                        .ok_or_else(|| format!("{f} takes one number"))?
                        .eval(w)
                };
                match f.as_str() {
                    "abs" => number(0)?.abs(),
                    "sqrt" => number(0)?.sqrt(),
                    "sin" => libm::sin(number(0)?.to_radians()),
                    "cos" => libm::cos(number(0)?.to_radians()),
                    _ => {
                        let args = args
                            .iter()
                            .map(|a| match a {
                                Expr::Name(n) if w.value(n).is_none() => Ok(Arg::Thing(n.clone())),
                                a => a.eval(w).map(Arg::Num),
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        w.call(f, &args)?
                    }
                }
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Name(String),
    Sign(&'static str),
}

fn tokens(text: &str) -> Result<Vec<Token>, String> {
    const SIGNS: [&str; 11] = ["<=", ">=", "<", ">", "+", "-", "*", "/", "(", ")", ","];
    let mut out = Vec::new();
    let mut rest = text.trim_start();
    while let Some(c) = rest.chars().next() {
        let len = if c.is_ascii_digit() || c == '.' {
            let mut end = 0;
            let b = rest.as_bytes();
            while end < b.len()
                && (b[end].is_ascii_digit()
                    || b[end] == b'.'
                    || (matches!(b[end], b'e' | b'E')
                        && b.get(end + 1)
                            .is_some_and(|n| n.is_ascii_digit() || *n == b'-'))
                    || (b[end] == b'-' && matches!(b[end - 1], b'e' | b'E')))
            {
                end += 1;
            }
            let n = rest[..end]
                .parse()
                .map_err(|_| format!("{:?} is not a number", &rest[..end]))?;
            out.push(Token::Num(n));
            end
        } else if c == '\'' {
            let end = rest[1..].find('\'').ok_or("a quote is never closed")?;
            let tail = &rest[end + 2..];
            let id = hash_id(tail);
            out.push(Token::Name(format!("{}{}", &rest[1..=end], &tail[..id])));
            end + 2 + id
        } else if c.is_alphabetic() || c == '_' || c == '#' {
            let end = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let end = end + hash_id(&rest[end..]);
            if end == 0 {
                return Err("# needs an object's number".into());
            }
            out.push(Token::Name(rest[..end].to_owned()));
            end
        } else {
            let s = SIGNS
                .iter()
                .find(|s| rest.starts_with(**s))
                .ok_or_else(|| format!("{c:?} means nothing here"))?;
            out.push(Token::Sign(s));
            s.len()
        };
        rest = rest[len..].trim_start();
    }
    Ok(out)
}

/// Length of a leading `#12`.
fn hash_id(s: &str) -> usize {
    let digits = s
        .strip_prefix('#')
        .map_or(0, |t| t.bytes().take_while(u8::is_ascii_digit).count());
    if digits > 0 { digits + 1 } else { 0 }
}

pub fn parse(text: &str) -> Result<Expr, String> {
    let mut p = Parser {
        tokens: tokens(text).map_err(|e| format!("{text:?}: {e}"))?,
        at: 0,
        overs: 0,
        inside: false,
    };
    let e = p.or().map_err(|e| format!("{text:?}: {e}"))?;
    match p.tokens.get(p.at) {
        None => Ok(e),
        Some(t) => Err(format!("{text:?}: did not expect {t:?}")),
    }
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    overs: usize,
    /// Within most, least or first.
    inside: bool,
}

impl Parser {
    fn sign(&mut self, s: &str) -> bool {
        let yes = matches!(self.tokens.get(self.at), Some(Token::Sign(t)) if *t == s);
        self.at += usize::from(yes);
        yes
    }

    fn word(&mut self, s: &str) -> bool {
        let yes = matches!(self.tokens.get(self.at), Some(Token::Name(t)) if t == s);
        self.at += usize::from(yes);
        yes
    }

    fn or(&mut self) -> Result<Expr, String> {
        let mut a = self.and()?;
        while self.word("or") {
            a = Expr::Bin(Op::Or, a.into(), self.and()?.into());
        }
        Ok(a)
    }

    fn and(&mut self) -> Result<Expr, String> {
        let mut a = self.not()?;
        while self.word("and") {
            a = Expr::Bin(Op::And, a.into(), self.not()?.into());
        }
        Ok(a)
    }

    fn not(&mut self) -> Result<Expr, String> {
        if self.word("not") {
            return Ok(Expr::Not(self.not()?.into()));
        }
        let a = self.sum()?;
        for (s, op) in [
            ("<=", Op::AtMost),
            (">=", Op::AtLeast),
            ("<", Op::Less),
            (">", Op::More),
        ] {
            if self.sign(s) {
                return Ok(Expr::Bin(op, a.into(), self.sum()?.into()));
            }
        }
        Ok(a)
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut a = self.product()?;
        loop {
            let op = if self.sign("+") {
                Op::Add
            } else if self.sign("-") {
                Op::Sub
            } else {
                return Ok(a);
            };
            a = Expr::Bin(op, a.into(), self.product()?.into());
        }
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut a = self.one()?;
        loop {
            let op = if self.sign("*") {
                Op::Mul
            } else if self.sign("/") {
                Op::Div
            } else {
                return Ok(a);
            };
            a = Expr::Bin(op, a.into(), self.one()?.into());
        }
    }

    fn one(&mut self) -> Result<Expr, String> {
        if self.sign("-") {
            return Ok(Expr::Neg(self.one()?.into()));
        }
        if self.sign("(") {
            let a = self.or()?;
            return if self.sign(")") {
                Ok(a)
            } else {
                Err("a bracket is never closed".into())
            };
        }
        let token = self.tokens.get(self.at).cloned();
        self.at += 1;
        match token {
            Some(Token::Num(n)) => Ok(Expr::Num(n)),
            Some(Token::Name(n)) if self.sign("(") => {
                let over = match n.as_str() {
                    "most" => Some(Over::Most),
                    "least" => Some(Over::Least),
                    "first" => Some(Over::First),
                    _ => None,
                };
                if over.is_some() && std::mem::replace(&mut self.inside, true) {
                    return Err(format!("{n} cannot go inside most, least or first"));
                }
                let mut args = Vec::new();
                while !self.sign(")") {
                    if !args.is_empty() && !self.sign(",") {
                        return Err("a bracket is never closed".into());
                    }
                    args.push(self.or()?);
                }
                let Some(over) = over else {
                    return Ok(Expr::Call(n, args));
                };
                self.inside = false;
                let [inner] = <[Expr; 1]>::try_from(args).map_err(|_| format!("{n} takes one"))?;
                self.overs += 1;
                Ok(Expr::Over(over, inner.into(), self.overs - 1))
            }
            Some(Token::Name(n)) => Ok(Expr::Name(n)),
            Some(t) => Err(format!("did not expect {t:?}")),
            None => Err("ends too early".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Two;
    impl World for Two {
        fn value(&self, name: &str) -> Option<f64> {
            (name == "two").then_some(2.0)
        }
        fn call(&self, f: &str, args: &[Arg]) -> Result<f64, String> {
            match (f, args) {
                ("x", [Arg::Thing(t)]) => Ok(t.len() as f64),
                _ => Err(format!("{f}{args:?}")),
            }
        }
    }

    fn eval(s: &str) -> Result<f64, String> {
        parse(s)?.eval(&Two)
    }

    #[test]
    fn arithmetic_and_things() {
        for (s, want) in [
            ("1 + 2 * 3", 7.0),
            ("(1 + 2) * -two", -6.0),
            ("8 / 2 / 2 - 1e-1", 1.9),
            ("x(mug) + x(mug#12) + x('tea cup'#3)", 3.0 + 6.0 + 9.0),
            ("two > 1 and not two >= 3", 1.0),
            ("two < 1 or 1 > 5", 0.0),
            ("sin(90) + sqrt(16)", 5.0),
            ("x(#7)", 2.0),
        ] {
            assert!((eval(s).unwrap() - want).abs() < 1e-12, "{s}");
        }
    }

    #[test]
    fn mistakes_are_named() {
        for (s, says) in [
            ("1 +", "too early"),
            ("(1", "never closed"),
            ("speed", "speed"),
            ("1 & 2", "'&'"),
            ("1 2", "did not expect"),
            ("most(least(1))", "inside"),
            ("'mug", "quote"),
            ("#", "number"),
        ] {
            let e = eval(s).unwrap_err();
            assert!(e.contains(says), "{s}: {e}");
        }
    }

    #[test]
    fn chances_are_told_from_amounts() {
        for (s, yes) in [
            ("moved(mug) > 1", true),
            ("most(moved(mug) > 1)", true),
            ("moved(mug)", false),
            ("first(moved(mug) > 1)", false),
            ("not (1 > 2)", true),
        ] {
            assert_eq!(parse(s).unwrap().is_yes_no(), yes, "{s}");
        }
    }
}
