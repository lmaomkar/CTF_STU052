# CTF Solution - STU052

My solution for the Capture the Flag challenge.

## How it works

The script `solver.py` does everything automatically:

1.  **Finds the Book**: Calculates the hash for my ID (STU052), finds the book with the hidden hash in the reviews, and generates FLAG1 from the title.
2.  **Finds the Fake Review**: Extracts the hash from the review text for FLAG2.
3.  **SHAP Analysis**: Trains a logistic regression model to distinguish between suspicious and genuine reviews. Then it uses SHAP to find the words that make a review look "genuine" to generate FLAG3.

## Running it

Just run the python script:

```bash
python solver.py
```

It will print the flags and save them to `flags.txt`.
