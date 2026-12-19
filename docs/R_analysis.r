# ==============================================================================
# Auxiliary Statistical Diagnostics in R (Linear Regression Model)
# ==============================================================================

library(readr)
library(dplyr)

# 1. Load data after feature engineering
df <- read_csv("final_data.csv", show_col_types = FALSE) #final_data.csv was obtained after taking a snap of the data after adding regression spend features in regression.py

# Filter to returning customers with positive observed future spend
df_reg <- df %>%
  filter(repeat_purchase_90d == 1, !is.na(spend_next_90d), spend_next_90d > 0) %>%
  mutate(log_spend = log(spend_next_90d))

# 2. Auxiliary log-level OLS model
# Note: spend_rate_365d is excluded due to exact collinearity with spend_365d
mod_ols <- lm(
  log_spend ~ spend_rate_tenure + spend_365d +
    value_per_detail + prior_mean_purchase_value + prior_std_purchase_value,
  data = df_reg
)

cat("--- OLS Summary ---\n")
print(summary(mod_ols))

# 3. Pairwise correlation matrix (multicollinearity / redundancy check)
vars_x <- df_reg %>%
  select(
    spend_rate_tenure,
    spend_365d,
    value_per_detail,
    prior_mean_purchase_value,
    prior_std_purchase_value
  )

cat("\n--- Correlation Matrix ---\n")
print(round(cor(vars_x, use = "complete.obs"), 3))

# 4. Ramsey RESET test (functional form misspecification)
df_reset <- model.frame(mod_ols)
df_reset$yhat <- fitted(mod_ols)

mod_reset <- lm(
  log_spend ~ spend_rate_tenure + spend_365d +
    value_per_detail + prior_mean_purchase_value + prior_std_purchase_value +
    I(yhat^2) + I(yhat^3),
  data = df_reset
)

cat("\n--- Ramsey RESET Test (ANOVA F-test) ---\n")
print(anova(mod_ols, mod_reset))

# 5. Heteroskedasticity-robust standard errors (HC1)
if (requireNamespace("sandwich", quietly = TRUE) &&
    requireNamespace("lmtest", quietly = TRUE)) {
  cat("\n--- Coefficients with HC1 Robust Standard Errors ---\n")
  print(lmtest::coeftest(mod_ols, vcov. = sandwich::vcovHC(mod_ols, type = "HC1")))
}