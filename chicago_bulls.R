# =========================
# PACKAGES (as used in class)
# =========================
library(tidyverse)
library(tidymodels)     # rsample, recipes, parsnip, workflows, yardstick, tune
library(themis)         # step_upsample
library(glmnet)         # engine for regularized GLMs
library(randomForest)   # engine for random forest
library(vip)            # variable importance (post-fit)
tidymodels_prefer()

# =========================
# 1) LOAD DATA
# =========================
set.seed(64)
raw <- read_csv("game.csv", show_col_types = FALSE) %>%
  mutate(game_date = as.Date(game_date))

rs_games <- raw %>% filter(season_type == "Regular Season")
po_games <- raw %>% filter(season_type == "Playoffs")

# =========================
# 2) BUILD TEAM–GAME LONG TABLE (home & away stacked)
#     -> then aggregate to TEAM–SEASON regular-season features
# =========================
stats_cols <- c(
  "fgm","fga","fg_pct","fg3m","fg3a","fg3_pct",
  "ftm","fta","ft_pct","oreb","dreb","reb","ast","blk","tov","pf",
  "pts","plus_minus"
)

home <- rs_games %>%
  transmute(
    season_id, game_id, game_date,
    team = team_name_home, wl = wl_home,
    across(all_of(paste0(stats_cols, "_home")),
           .names = "{sub('_home','',col)}")
  )

away <- rs_games %>%
  transmute(
    season_id, game_id, game_date,
    team = team_name_away, wl = wl_away,
    across(all_of(paste0(stats_cols, "_away")),
           .names = "{sub('_away','',col)}")
  )

long <- bind_rows(home, away) %>%
  mutate(win = if_else(wl == "W", 1, 0))

team_season <- long %>%
  group_by(season_id, team) %>%
  summarise(
    across(all_of(stats_cols), ~mean(.x, na.rm = TRUE)),
    win_rate = mean(win, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  rename(
    pts_avg = pts,
    plus_minus_avg = plus_minus
  )

# Calendar anchor for each season (first RS game)
season_first_dates <- rs_games %>%
  group_by(season_id) %>%
  summarise(first_date = min(as.Date(game_date), na.rm = TRUE), .groups = "drop")

team_season <- team_season %>% left_join(season_first_dates, by = "season_id")

# =========================
# 3) LABEL CHAMPIONS (Playoffs) & ALIGN WITH REGULAR SEASON
#    NOTE: in this dataset, playoffs season_id = regular-season season_id + 20000
# =========================
champs_po <- po_games %>%
  group_by(season_id) %>%
  filter(game_date == max(game_date, na.rm = TRUE)) %>%
  mutate(
    winner_home = if_else(wl_home == "W", team_name_home, NA_character_),
    winner_away = if_else(wl_away == "W", team_name_away, NA_character_)
  ) %>%
  summarise(champion_team = coalesce(first(na.omit(winner_home)),
                                     first(na.omit(winner_away))),
            .groups = "drop")

dat <- team_season %>%
  mutate(season_id_po = season_id + 20000) %>%
  left_join(champs_po, by = c("season_id_po" = "season_id")) %>%
  select(-season_id_po) %>%
  mutate(is_champion = factor(if_else(team == champion_team, 1, 0)))

# =========================
# 4) DEFINE TRAIN VS TEST (test = 1990–1991; train = seasons before that)
# =========================
# 1990–1991 regular season starts Oct-1990; we hold that entire season out.
train_dat <- dat %>%
  filter(first_date >= as.Date("1981-10-01"),
         first_date <  as.Date("1990-10-01"),
         !is.na(champion_team)) %>%
  select(
    season_id, team, is_champion,
    win_rate, plus_minus_avg, pts_avg,
    fg_pct, fg3_pct, ft_pct, reb, ast, blk, tov, fga, fg3a
  )

test_1991 <- dat %>%
  filter(first_date >= as.Date("1990-10-01"),
         first_date <  as.Date("1991-10-01")) %>%
  select(
    season_id, team, is_champion,
    win_rate, plus_minus_avg, pts_avg,
    fg_pct, fg3_pct, ft_pct, reb, ast, blk, tov, fga, fg3a
  )

# Quick sanity:
n_groups <- n_distinct(train_dat$season_id)
message("Training seasons (groups): ", n_groups)

# =========================
# 5) RESAMPLING: GROUPED K-FOLD BY SEASON (no leakage)
# =========================

v_folds <- min(10, max(3, n_groups))  # keep it valid even if few seasons
folds <- group_vfold_cv(train_dat, group = season_id, v = v_folds)

metrics_cls <- metric_set(roc_auc, accuracy, f_meas, recall, precision)

# =========================
# 6) RECIPE (simple, as requested)
#     - remove zero-variance
#     - normalize numeric predictors
#     - optional upsampling for the positive class
# =========================
rec <- recipe(is_champion ~ ., data = train_dat) %>%
  update_role(season_id, team, new_role = "id") %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_upsample(is_champion)

# =========================
# 7) MODELS (taught in class)
#    A) Regularized logistic regression (glmnet)
#    B) Random forest (randomForest)
# =========================
log_spec <- logistic_reg(
  penalty = tune(),   # lambda
  mixture = tune()    # 0=ridge .. 1=lasso
) %>% set_engine("glmnet")

rf_spec <- rand_forest(
  mtry  = tune(),
  min_n = tune(),
  trees = 1000
) %>% set_mode("classification") %>%
  set_engine("randomForest")

wf_log <- workflow() %>% add_model(log_spec) %>% add_recipe(rec)
wf_rf  <- workflow() %>% add_model(rf_spec)  %>% add_recipe(rec)

# =========================
# 8) GRIDS & TUNING
# =========================
log_grid <- grid_regular(
  penalty(range = c(-4, 1)),  # 1e-4 .. 10
  mixture(range = c(0, 1)),   # ridge..lasso
  levels = 6
)

n_pred <- train_dat %>%
  select(-season_id, -team, -is_champion) %>%
  ncol()

predictors_df <- train_dat %>%
  select(-season_id, -team, -is_champion)


rf_grid <- grid_regular(
  finalize(mtry(), predictors_df),
  min_n(),
  levels = 6
)

ctrl <- control_grid(save_pred = TRUE)

res_log <- tune_grid(
  wf_log,
  resamples = folds,
  grid = log_grid,
  metrics = metrics_cls,
  control = ctrl
)

res_rf <- tune_grid(
  wf_rf,
  resamples = folds,
  grid = rf_grid,
  metrics = metrics_cls,
  control = ctrl
)

# =========================
# 9) MODEL COMPARISON (CV metrics)
# =========================
log_metrics <- collect_metrics(res_log) %>% mutate(model = "glmnet")
rf_metrics  <- collect_metrics(res_rf)  %>% mutate(model = "random_forest")

model_cmp <- bind_rows(log_metrics, rf_metrics) %>%
  filter(.metric %in% c("roc_auc","f_meas","recall","precision","accuracy")) %>%
  group_by(model, .metric) %>%
  summarise(mean = mean(mean, na.rm = TRUE),
            sd   = sd(mean, na.rm = TRUE),
            .groups = "drop") %>%
  arrange(.metric, desc(mean))

print(model_cmp)

# =========================
# 10) CHOOSE BEST BY AUC, FINALIZE, REFIT ON ALL TRAIN
# =========================
best_log <- select_best(res_log, metric = "roc_auc")
best_rf  <- select_best(res_rf,  metric = "roc_auc")

final_log <- finalize_workflow(wf_log, best_log)
final_rf  <- finalize_workflow(wf_rf,  best_rf)

fit_log <- fit(final_log, data = train_dat)
fit_rf  <- fit(final_rf,  data = train_dat)

# =========================
# 11) MODEL UNDERSTANDING (simple)
# =========================
# Variable importance for RF
try(vip(extract_fit_parsnip(fit_rf)$fit))

# For glmnet, coefficient inspection (optional)
# tidy(extract_fit_parsnip(fit_log)$fit, penalty = best_log$penalty)

# =========================
# 12) PROSPECTIVE TEST: 1990–1991 (Bulls)
# =========================
pred_1991_log <- predict(fit_log, new_data = test_1991, type = "prob") %>%
  bind_cols(test_1991 %>% select(season_id, team))

pred_1991_rf <- predict(fit_rf,  new_data = test_1991, type = "prob") %>%
  bind_cols(test_1991 %>% select(season_id, team))

bulls_log <- pred_1991_log %>%
  filter(team == "Chicago Bulls") %>%
  transmute(model = "glmnet", team, prob_win_title = .pred_1)

bulls_rf <- pred_1991_rf %>%
  filter(team == "Chicago Bulls") %>%
  transmute(model = "random_forest", team, prob_win_title = .pred_1)

bulls_pred <- bind_rows(bulls_log, bulls_rf)
print(bulls_pred)

# Save all 1990–1991 teams' probabilities (appendix)
pred_1991 <- pred_1991_log %>%
  select(team, prob_glmnet = .pred_1) %>%
  left_join(pred_1991_rf %>% select(team, prob_rf = .pred_1), by = "team") %>%
  arrange(desc(prob_glmnet))
write_csv(pred_1991, "predictions_1990_91_all_teams.csv")
