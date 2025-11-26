# Reflection

I started by taking the hash of my ID (STU052) and searching for it in the reviews dataset. It took a bit of debugging because I initially assumed the `parent_asin` would always be present, but for the fake review it turned out to be missing (NaN). I had to update my script to fallback to using the `asin` column to link the review to the correct book.

Once I found the book (which had the expected 1234 ratings and 5.0 average), getting the first two flags was pretty straightforward.

For the third flag, I set up a simple sentiment analysis using TF-IDF and Logistic Regression. I defined "suspicious" reviews as short ones with superlatives, and "genuine" ones as longer, more detailed reviews. The tricky part was that there weren't many reviews to train on for this specific book, so I had to add a couple of dummy examples to make sure the model had both classes to learn from. After training, I used SHAP to see which words pushed the model towards the "genuine" label. The top words were "amazing", "best", and "perfect", which I used to generate the final flag.
