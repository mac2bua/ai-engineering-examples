# TASK: Simplify the following code
def process_numbers(nums):
    result = []
    for i in range(len(nums)):
        if nums[i] % 2 == 0:
            sq = nums[i] * nums[i]
            result.append(sq)
    return result

# MY SOLUTION
from typing import List

def process_numbers(nums: List[int]) -> List[int]:
    """
    Return a list of all the even numbers squared

    Args:
        nums (List[int]): the list of numbers to process.

    Returns:
        List[int]: a list containing only the squared of the even numbers from nums.
    """
    result = [num * num for num in nums if num % 2 == 0]
    return result

# TASK: Let’s refactor unsafe file I/O into a concise, safe pattern.

def read_first_line(filename):
    f = open(filename)
    line = f.readline()
    f.close()
    return line

# MY SOLUTION

def read_first_line(filename: str) -> str:
    """
    Read the file 'filename' and return the first line

    Args:
        filename (str): the name of the file.
    Returns:
        str: the first line of the file.
    """
    with open(filename, 'r') as f:
        line = f.readline()
    return line

# TASK: Performance Tip #1 – Avoid Inefficient String Concatenation

def concat_words(words):
    s = ""
    for w in words:
        s += w + " "
    return s.strip()

# MY SOLUTION:

def concat_words(words: List[str]) -> str:
    """
    Concatenate all the strings in the list words.

    Args:
        words (List[str]): a list containing strings.

    Returns:
        str: the result of concatenating all the strings in the list words.

    Example:
        >>> concat_words(["abc", "def", "gh"])
        "abc def gh"
    """
    return " ".join(words)

# TASK: Safety Tip #1 – Exception Handling

def divide(a, b):
    return a / b

# MY SOLUTION
from typing import Optional

def divide(a: float, b: float) -> Optional[float]:
    """
    Divide the number a by the number b.

    Args:
        a (float): The numerator.
        b (float): The denominator.

    Returns:
        Optional[float]: The result of dividing a by b if b != 0, None otherwise.
    """
    try:
        res = a/b
    except ZeroDivisionError:
        return None
    return res

