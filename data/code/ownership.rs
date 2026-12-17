// Ownership: each value has one owner, and the value is dropped when the owner
// goes out of scope. Borrowing lets a function read or write without taking it.

fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    if a.len() >= b.len() { a } else { b }
}

fn total(values: &[i64]) -> i64 {
    values.iter().sum()
}

fn main() {
    let owned = String::from("borrowed text");
    let picked = longest(&owned, "another string");
    println!("{picked}");

    let numbers = vec![3, 1, 4, 1, 5];
    println!("{}", total(&numbers)); // borrowed, so `numbers` is still usable
}
