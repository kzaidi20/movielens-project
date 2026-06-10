##########################################################
# MovieLens Movie Recommendation System
# HarvardX PH125.9x - Data Science Capstone
# R script Submission by Khadija Zaidi
#########################################################

options(digits = 5)
options(pillar.sigfig = 5)

#Download necessary packages
pkgs <- c("tidyverse", "caret", "lubridate", "knitr")
new_pkgs <- pkgs[!pkgs %in% installed.packages()[, "Package"]]
if(length(new_pkgs)) {
  install.packages(new_pkgs, repos = "http://cran.us.r-project.org",
                   dependencies = TRUE)
}

library(tidyverse)
library(caret)
library(lubridate)
library(knitr)

##########################################################
# PART 1: Create edx and final_holdout_test sets
# (Course-provided code)
##########################################################


options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data
set.seed(1, sample.kind = "Rounding") # if using R 3.6 or later
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>%
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)


##########################################################
# PART 2: Exploratory Data Analysis
##########################################################

# Basic dimensions
cat("edx dimensions:", dim(edx), "\n")
cat("Number of unique users:", n_distinct(edx$userId), "\n")
cat("Number of unique movies:", n_distinct(edx$movieId), "\n")
cat("Rating range:", range(edx$rating), "\n")
cat("Mean rating:", mean(edx$rating), "\n")

# Distribution of ratings
edx %>%
  ggplot(aes(rating)) +
  geom_histogram(binwidth = 0.5, fill = "steelblue", color = "white") +
  labs(title = "Distribution of Ratings", x = "Rating", y = "Count") +
  scale_y_continuous(labels = scales::comma)

# Number of ratings per movie
edx %>%
  count(movieId) %>%
  ggplot(aes(n)) +
  geom_histogram(bins = 50, fill = "steelblue", color = "white") +
  scale_x_log10() +
  labs(title = "Ratings per Movie (log scale)", x = "Number of Ratings", y = "Count")


# Number of ratings per user
edx %>%
  count(userId) %>%
  ggplot(aes(n)) +
  geom_histogram(bins = 50, fill = "steelblue", color = "white") +
  scale_x_log10() +
  labs(title = "Ratings per User (log scale)", x = "Number of Ratings", y = "Count")


##########################################################
# PART 3: Set up training/test split within edx
# (The final_holdout_test is used at the very end)
##########################################################

set.seed(1, sample.kind = "Rounding")
test_index <- createDataPartition(y = edx$rating, times = 1, p = 0.1, list = FALSE)
train_set <- edx[-test_index,]
temp_test  <- edx[test_index,]

# Ensure test set only contains users/movies also in the training set
test_set <- temp_test %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

# Return removed rows to training set
removed <- anti_join(temp_test, test_set)
train_set <- rbind(train_set, removed)
rm(test_index, temp_test, removed)

# The training set contains 8,100,065 rows
# The test set contains 899,990 rows


##########################################################
# PART 4: RMSE function
##########################################################

RMSE <- function(true_ratings, predicted_ratings) {
  sqrt(mean((true_ratings - predicted_ratings)^2))
}


##########################################################
# PART 5: Model 1 - Naive Baseline (global mean)
##########################################################

mu <- mean(train_set$rating)
cat("Global mean rating (mu):", mu, "\n")

naive_rmse <- RMSE(test_set$rating, mu)
cat("Model 1 - Naive Baseline RMSE:", naive_rmse, "\n")

# Store results in a tibble for comparison
rmse_results <- tibble(
  Method = "Model 1: Naive Baseline (mean only)",
  RMSE   = naive_rmse
)

rmse_results # RMSE for Model 1 is 1.0601

##########################################################
# PART 6: Model 2 - Movie Effect (b_i)
#
# This model captures movie-specific bias 
# Purpose: Some movies are rated higher than average, while others lower
##########################################################

movie_avgs <- train_set %>%
  group_by(movieId) %>%
  summarise(b_i = mean(rating - mu))

predicted_ratings <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  mutate(pred = mu + b_i) %>%
  pull(pred)

model2_rmse <- RMSE(test_set$rating, predicted_ratings)
cat("Model 2 - Movie Effect RMSE:", model2_rmse, "\n")

rmse_results <- bind_rows(rmse_results,
  tibble(Method = "Model 2: Movie Effect (b_i)", RMSE = model2_rmse))

rmse_results # RMSE for Model 2 is 0.94296

##########################################################
# PART 7: Model 3 - Movie + User Effects (b_i + b_u)
#
# This model also captures user-specific effects 
# Purpose: Users also differ in the way they rate
##########################################################

user_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarise(b_u = mean(rating - mu - b_i))

predicted_ratings <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

model3_rmse <- RMSE(test_set$rating, predicted_ratings)
cat("Model 3 - Movie + User Effects RMSE:", model3_rmse, "\n")

rmse_results <- bind_rows(rmse_results,
  tibble(Method = "Model 3: Movie + User Effects (b_i + b_u)", RMSE = model3_rmse))

rmse_results # RMSE for Model 3 is 0.86468

##########################################################
# PART 8: Model 4 - Regularized Movie + User Effects
#
# This model regularizes movie and user effects
# Purpose: Movies/users with very few ratings produce noisy estimates.
# Regularization shrinks extreme estimates toward zero by
# penalizing large b_i and b_u values via a penalty lambda.
#
# I am choosing lambda through cross-validation on the edx test set.
##########################################################

lambdas <- seq(0, 10, 0.25)

rmses_lambda <- sapply(lambdas, function(lambda) {
  
  b_i <- train_set %>%
    group_by(movieId) %>%
    summarise(b_i = sum(rating - mu) / (n() + lambda))
  
  b_u <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    group_by(userId) %>%
    summarise(b_u = sum(rating - mu - b_i) / (n() + lambda))
  
  predicted <- test_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    mutate(pred = mu + b_i + b_u) %>%
    pull(pred)
  
  RMSE(test_set$rating, predicted)
})

# Plot lambda tuning curve
tibble(lambda = lambdas, RMSE = rmses_lambda) %>%
  ggplot(aes(lambda, RMSE)) +
  geom_point() +
  geom_line() +
  labs(title = "Regularization: RMSE vs Lambda",
       x = expression(lambda), y = "RMSE")

best_lambda <- lambdas[which.min(rmses_lambda)]
cat("Best lambda:", best_lambda, "\n")

# Best value for lambda is 5

# Refit with best lambda
b_i_reg <- train_set %>%
  group_by(movieId) %>%
  summarise(b_i = sum(rating - mu) / (n() + best_lambda))

b_u_reg <- train_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  group_by(userId) %>%
  summarise(b_u = sum(rating - mu - b_i) / (n() + best_lambda))

predicted_ratings <- test_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  left_join(b_u_reg, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

model4_rmse <- RMSE(test_set$rating, predicted_ratings)
cat("Model 4 - Regularized Movie + User Effects RMSE:", model4_rmse, "\n")

rmse_results <- bind_rows(rmse_results,
  tibble(Method = paste0("Model 4: Regularized b_i + b_u (lambda=", best_lambda, ")"),
         RMSE = model4_rmse))

rmse_results # RMSE for Model 4 is 0.86414

##########################################################
# PART 9: Model 5 - Add Genre Effect (b_g)
#
# This model captures genre effects
# Purpose: Some genres may be more popular than others
##########################################################

genre_avgs <- train_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  left_join(b_u_reg, by = "userId") %>%
  group_by(genres) %>%
  summarise(b_g = mean(rating - mu - b_i - b_u))

predicted_ratings <- test_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  left_join(b_u_reg, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  mutate(b_g = replace_na(b_g, 0),
         pred = mu + b_i + b_u + b_g) %>%
  pull(pred)

model5_rmse <- RMSE(test_set$rating, predicted_ratings)
cat("Model 5 - + Genre Effect RMSE:", model5_rmse, "\n")

rmse_results <- bind_rows(rmse_results,
  tibble(Method = "Model 5: Regularized b_i + b_u + b_g", RMSE = model5_rmse))

rmse_results # RMSE for Model 5 is 0.86381

##########################################################
# PART 10: Model 6 - Add Time Effect (b_t)
#
# This model captures time effects
# Purpose: Ratings may exhibit temporal patterns, meaning rating behaviour
# may change over time (e.g. older classic movies may see surges when re-released). 
#
# Here, I am rounding timestamps to the nearest week and estimate a weekly time bias.
##########################################################

# Convert Unix timestamp to week number
train_set <- train_set %>%
  mutate(date = lubridate::as_datetime(timestamp),
         week = lubridate::round_date(date, unit = "week"))

test_set <- test_set %>%
  mutate(date = lubridate::as_datetime(timestamp),
         week = lubridate::round_date(date, unit = "week"))

time_avgs <- train_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  left_join(b_u_reg, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  mutate(b_g = replace_na(b_g, 0)) %>%
  group_by(week) %>%
  summarise(b_t = mean(rating - mu - b_i - b_u - b_g))

predicted_ratings <- test_set %>%
  left_join(b_i_reg, by = "movieId") %>%
  left_join(b_u_reg, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  left_join(time_avgs, by = "week") %>%
  mutate(b_g = replace_na(b_g, 0),
         b_t = replace_na(b_t, 0),
         pred = mu + b_i + b_u + b_g + b_t) %>%
  pull(pred)

model6_rmse <- RMSE(test_set$rating, predicted_ratings)
cat("Model 6 - + Time Effect RMSE:", model6_rmse, "\n")

rmse_results <- bind_rows(rmse_results,
  tibble(Method = "Model 6: Reg. b_i + b_u + b_g + b_t", RMSE = model6_rmse))

rmse_results # RMSE for Model 6 is 0.86367

##########################################################
# PART 11: Summary of model development results
##########################################################

cat("\n=== Model Comparison (edx test set) ===\n")
rmse_results %>%
  arrange(RMSE) %>%
  print()

# The best model is Model 6, with a RMSE of 0.86367

##########################################################
# PART 12: Final model - evaluate on final_holdout_test
#
# I am refitting the best-performing model on the FULL edx set
# (not just the 90% training split) before predicting on
# final_holdout_test, to give the model the maximum
# amount of information.
#
# This section runs ONCE with the final model only.
##########################################################

cat("\n=== Final Evaluation on final_holdout_test ===\n")

mu_final <- mean(edx$rating)

b_i_final <- edx %>%
  group_by(movieId) %>%
  summarise(b_i = sum(rating - mu_final) / (n() + best_lambda))

b_u_final <- edx %>%
  left_join(b_i_final, by = "movieId") %>%
  group_by(userId) %>%
  summarise(b_u = sum(rating - mu_final - b_i) / (n() + best_lambda))

b_g_final <- edx %>%
  left_join(b_i_final, by = "movieId") %>%
  left_join(b_u_final, by = "userId") %>%
  group_by(genres) %>%
  summarise(b_g = mean(rating - mu_final - b_i - b_u))

edx_final_time <- edx %>%
  mutate(date = lubridate::as_datetime(timestamp),
         week = lubridate::round_date(date, unit = "week"))

b_t_final <- edx_final_time %>%
  left_join(b_i_final, by = "movieId") %>%
  left_join(b_u_final, by = "userId") %>%
  left_join(b_g_final, by = "genres") %>%
  mutate(b_g = replace_na(b_g, 0)) %>%
  group_by(week) %>%
  summarise(b_t = mean(rating - mu_final - b_i - b_u - b_g))

final_holdout_test_time <- final_holdout_test %>%
  mutate(date = lubridate::as_datetime(timestamp),
         week = lubridate::round_date(date, unit = "week"))

predicted_final_effects <- final_holdout_test_time %>%
  left_join(b_i_final, by = "movieId") %>%
  left_join(b_u_final, by = "userId") %>%
  left_join(b_g_final, by = "genres") %>%
  left_join(b_t_final, by = "week") %>%
  mutate(b_g = replace_na(b_g, 0),
         b_t = replace_na(b_t, 0),
         pred = mu_final + b_i + b_u + b_g + b_t) %>%
  pull(pred)

final_rmse_effects <- RMSE(final_holdout_test$rating, predicted_final_effects)

#The final RMSE based on the final holdout test set is 0.86431

cat("Final RMSE (Regularized Effects Model) on final_holdout_test:", final_rmse_effects, "\n")


## End of R script ##
