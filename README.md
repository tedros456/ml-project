# Book Recommendation System

**Software Engineering A — Project Group 7**

A machine learning project that predicts book ratings and recommends unread books using the Goodbooks-10k dataset. It compares a baseline model with SVD matrix factorization using the [Surprise](https://surpriselib.com/) library.

## Overview

- **Task:** Predict users' ratings (1–5 stars) and rank books they have not rated.
- **Dataset:** Goodbooks-10k, with approximately 5.6 million ratings across 10,000 books.
- **Models:** Surprise `BaselineOnly` and `SVD`.
- **Evaluation:** RMSE and top-10 precision/recall on a random 80/20 train/test split (seed 42).

## Results

| Model | SVD factors | RMSE | Precision@10* | Recall@10 |
|---|---:|---:|---:|---:|
| Baseline | — | 0.8562 | 0.7247 | 0.3368 |
| SVD | 20 | 0.8323 | 0.7489 | 0.3559 |
| SVD | 50 | 0.8312 | 0.7636 | 0.3652 |
| SVD | 100 | 0.8310 | 0.7734 | 0.3721 |

The 100-factor SVD had the best scores in this experiment. Differences in RMSE between the SVD configurations are small; the ranking metrics show a larger separation.

*The notebook's precision calculation counts relevant hits among the top 10 test-set predictions and divides by the number of those predictions estimated at 4 or higher. Recall divides the hits by the user's relevant held-out ratings (ratings of 4 or 5). These metrics are computed over held-out ratings, not over every book available for recommendation.

RMSE measures the typical size of rating-prediction errors, so lower is better. Precision and recall measure how well highly rated books are surfaced, so higher is better. Since model settings were compared on the test set, use these results as a project comparison rather than an unbiased estimate of future performance.

## How it works

1. Load `ratings.csv` and `books.csv`; drop ratings rows with missing user, book, or rating values and remove duplicate user-book pairs.
2. Split the ratings 80/20 for training and testing using seed 42.
3. Fit `BaselineOnly`, then fit SVD models with 20, 50, and 100 factors.
4. Compare RMSE and top-10 precision/recall on the same held-out test set.
5. Use `top_n_for_user(user_id)` to rank unread books for a user. The final notebook cell restricts candidates to books with at least 500 ratings and ranks them using unclipped SVD scores. `liked_by_user(user_id)` displays books the user rated five stars.

### Models

- **Baseline:** estimates a rating from the overall average, adjusted for the user's typical rating behavior and the book's typical rating.
- **SVD:** learns latent preference factors for users and books. It predicts a rating using the match between a user's and a book's factors, along with user and book biases. `n_factors` controls the number of learned factors.

### Try a recommendation

After running the notebook cells, use the helper functions for a user ID in the dataset:

```python
user_id = 42738
top_n_for_user(user_id)
liked_by_user(user_id)
```

`top_n_for_user` returns up to 10 candidate books with their IDs, scores, titles, and authors. Candidate books must have at least 500 ratings and must not already appear in that user's ratings. The `score` is an unclipped model estimate used for ranking, not a probability; it may fall outside the 1–5 rating range.

## Dataset

The project uses the [Goodbooks-10k dataset](https://github.com/zygmuntz/goodbooks-10k):

- `ratings.csv`: `user_id`, `book_id`, and `rating`
- `books.csv`: book metadata, including `title` and `authors`

The notebook reads both files from its current working directory. The ratings file may not be included in a repository checkout because of its size. If either file is missing, download the dataset from the source above and put the files beside the notebook. Check the dataset's license before reusing it.

## Run the notebook

Run these commands from the project directory:

```bash
python -m pip install numpy pandas scikit-surprise
```

Then open `Book_recs.ipynb` in Jupyter, VS Code, or Google Colab and run the cells from top to bottom. The SVD tuning runs take around 10 minutes or more on a laptop. Restarting the kernel requires rerunning the earlier cells.

## Project files

```text
.
├── Book_recs.ipynb
├── README.md
├── ratings.csv   # input ratings data (may be untracked)
└── books.csv     # input book metadata (may be untracked)
```

## Limitations

- The results use a single random train/test split; small differences may be due to the split.
- The test set was also used to compare SVD settings, so the reported best result may be optimistic. A separate validation set would be more appropriate for model selection.
- Ranking metrics are calculated only for each user's held-out ratings, not against the full catalogue, so they do not represent a full-catalogue recommendation evaluation.
- Recommendations can favor popular books, and the dataset contains duplicate editions.
- New users and books with few ratings are difficult to recommend for (the cold-start problem).

## Future work

- Add a content-based or hybrid model using book tags and genres.
- Consolidate duplicate editions in recommendations.
- Use a validation set or cross-validation for model selection.
- Evaluate ranking quality against the full catalogue.

## Contributors / Group Members

- **Adedipe Teminioluwa Joshua 24/0140** (model development, evaluation, report)
- **Adedeji Samod Adebayo 24/0698** (github repo and readme)
-  **Olisambu Samuel Nwakor 24/0028** (conclusion and future work)
- **Adetimehin Rereoluwa Paul 24/2122**(Methodology section)
- **Amubieya David O.  24/2380** (Introduction & Dataset sections)
- **Inaro Tedros Chukwuka 24/0086** (proofread and format the project)
- **Fasanmi Okikiola Morayo 24/1348** (Results table and limitations)




## Acknowledgements

Dataset: [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k). Recommendation algorithms: [Surprise](https://surpriselib.com/).
