def double(x):
    return x * 2


def triple(x):
    return x * 3


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b


def square(x):
    return x * x


def cube(x):
    return x * x * x


def is_even(n):
    return n % 2 == 0


def is_odd(n):
    return n % 2 == 1


def is_positive(n):
    return n > 0


def maximum(a, b):
    if a > b:
        return a
    return b


def minimum(a, b):
    if a < b:
        return a
    return b


def absolute(n):
    if n < 0:
        return -n
    return n


def count_words(text):
    return len(text.split())


def first_word(text):
    words = text.split()
    return words[0]


def reverse_text(text):
    return text[::-1]


def upper_text(text):
    return text.upper()


def lower_text(text):
    return text.lower()


def total(numbers):
    result = 0
    for n in numbers:
        result = result + n
    return result


def largest(numbers):
    best = numbers[0]
    for n in numbers:
        if n > best:
            best = n
    return best


def smallest(numbers):
    best = numbers[0]
    for n in numbers:
        if n < best:
            best = n
    return best


def count_items(numbers):
    count = 0
    for n in numbers:
        count = count + 1
    return count


def average(numbers):
    return total(numbers) / len(numbers)


def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result = result * i
    return result


def power(base, exponent):
    result = 1
    for i in range(exponent):
        result = result * base
    return result


def is_palindrome(text):
    return text == text[::-1]


def find_index(numbers, target):
    for i in range(len(numbers)):
        if numbers[i] == target:
            return i
    return -1


def contains(numbers, target):
    for n in numbers:
        if n == target:
            return True
    return False


def clamp(n, low, high):
    if n < low:
        return low
    if n > high:
        return high
    return n


def celsius_to_fahrenheit(c):
    return c * 9 / 5 + 32


def fahrenheit_to_celsius(f):
    return (f - 32) * 5 / 9


def area_of_rectangle(width, height):
    return width * height


def perimeter_of_rectangle(width, height):
    return 2 * (width + height)


def area_of_circle(radius):
    return 3.14159 * radius * radius


def hypotenuse(a, b):
    return (a * a + b * b) ** 0.5


def main():
    print(double(4))
    print(add(2, 3))
    print(factorial(5))


if __name__ == "__main__":
    main()
