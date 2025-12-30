package com.example.ml.preprocessing;

import java.util.*;
import java.util.stream.Collectors;

public class Preprocessor {

    private final DataLoader.RawData raw;

    public Preprocessor(DataLoader.RawData raw) {
        this.raw = raw;
    }

    public record ProcessedData(double[][] X, int[] y, int numericCount, int totalFeatures) {

        public record Split(double[][] xTrain, int[] yTrain, double[][] xTest, int[] yTest) {}

        public Split trainTestSplit(double trainRatio, Random rnd) {
            int n = y.length;
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < n; i++) idx.add(i);
            Collections.shuffle(idx, rnd);

            int nTrain = (int) Math.round(n * trainRatio);

            double[][] xTrain = new double[nTrain][];
            int[] yTrain = new int[nTrain];
            double[][] xTest = new double[n - nTrain][];
            int[] yTest = new int[n - nTrain];

            for (int i = 0; i < n; i++) {
                int j = idx.get(i);
                if (i < nTrain) {
                    xTrain[i] = X[j];
                    yTrain[i] = y[j];
                } else {
                    xTest[i - nTrain] = X[j];
                    yTest[i - nTrain] = y[j];
                }
            }
            return new Split(xTrain, yTrain, xTest, yTest);
        }
    }

    public ProcessedData process() {

        final String TARGET = "Churn";

        // 1) drop columns that should not be used
        Set<String> drop = new HashSet<>();
        if (raw.headers().contains("customerID")) drop.add("customerID");

        // 2) build feature columns
        List<String> featureCols = raw.headers().stream()
                .filter(h -> !h.equals(TARGET))
                .filter(h -> !drop.contains(h))
                .collect(Collectors.toList());

        // 3) copy rows, normalize missing
        List<Map<String, String>> rows = raw.rows().stream()
                .map(HashMap::new)
                .collect(Collectors.toList());

        // 4) Special fix for Telco dataset:
        // TotalCharges sometimes has empty string because it's stored as " " for new customers.
        // We'll normalize and later impute.
        for (Map<String, String> r : rows) {
            if (r.containsKey("TotalCharges")) {
                String v = norm(r.get("TotalCharges"));
                r.put("TotalCharges", v == null ? null : v);
            }
        }

        // 5) Impute missing: numeric->mean, categorical->mode
        imputeMissing(rows, featureCols);

        // 6) Detect numeric vs categorical
        List<String> numeric = new ArrayList<>();
        List<String> categorical = new ArrayList<>();
        for (String col : featureCols) {
            if (isNumericColumn(rows, col)) numeric.add(col);
            else categorical.add(col);
        }

        // 7) vocab for categorical one-hot
        Map<String, List<String>> vocab = new HashMap<>();
        for (String col : categorical) {
            List<String> uniq = rows.stream()
                    .map(r -> r.get(col))
                    .distinct()
                    .sorted()
                    .collect(Collectors.toList());
            vocab.put(col, uniq);
        }

        // 8) total feature size
        int d = numeric.size();
        for (String col : categorical) d += vocab.get(col).size();

        int n = rows.size();
        double[][] X = new double[n][d];
        int[] y = new int[n];

        // 9) Build matrix
        for (int i = 0; i < n; i++) {
            Map<String, String> r = rows.get(i);

            y[i] = parseLabel(r.get(TARGET));

            int k = 0;

            // numeric first
            for (String col : numeric) {
                X[i][k++] = Double.parseDouble(r.get(col));
            }

            // one-hot categorical
            for (String col : categorical) {
                String val = r.get(col);
                for (String cat : vocab.get(col)) {
                    X[i][k++] = val.equals(cat) ? 1.0 : 0.0;
                }
            }
        }

        // 10) standardize only numeric part (first numeric.size columns)
        standardizeFirstK(X, numeric.size());

        System.out.println("Preprocessing finished.");
        System.out.println("Numeric features: " + numeric.size());
        System.out.println("Categorical one-hot features: " + (d - numeric.size()));
        System.out.println("Total features: " + d);

        return new ProcessedData(X, y, numeric.size(), d);
    }

    private static int parseLabel(String v) {
        if (v == null) return 0;
        String s = v.trim();
        return (s.equalsIgnoreCase("Yes") || s.equals("1") || s.equalsIgnoreCase("true")) ? 1 : 0;
    }

    private static String norm(String v) {
        if (v == null) return null;
        String s = v.trim();
        if (s.isEmpty()) return null;
        if (s.equalsIgnoreCase("na") || s.equalsIgnoreCase("null") || s.equalsIgnoreCase("nan")) return null;
        return s;
    }

    private static boolean isNumericColumn(List<Map<String, String>> rows, String col) {
        int checked = 0, ok = 0;
        for (Map<String, String> r : rows) {
            String s = norm(r.get(col));
            if (s == null) continue;
            checked++;
            try {
                Double.parseDouble(s);
                ok++;
            } catch (Exception ignored) {}
            if (checked >= 80) break;
        }
        return checked > 0 && ok >= (int) (0.9 * checked);
    }

    private static void imputeMissing(List<Map<String, String>> rows, List<String> cols) {

        for (String col : cols) {
            boolean numeric = isNumericColumn(rows, col);

            if (numeric) {
                double mean = rows.stream()
                        .map(r -> norm(r.get(col)))
                        .filter(Objects::nonNull)
                        .mapToDouble(s -> {
                            try { return Double.parseDouble(s); }
                            catch (Exception e) { return Double.NaN; }
                        })
                        .filter(v -> !Double.isNaN(v))
                        .average()
                        .orElse(0.0);

                for (Map<String, String> r : rows) {
                    String v = norm(r.get(col));
                    if (v == null) r.put(col, String.valueOf(mean));
                    else r.put(col, v);
                }

            } else {
                String mode = rows.stream()
                        .map(r -> norm(r.get(col)))
                        .filter(Objects::nonNull)
                        .collect(Collectors.groupingBy(x -> x, Collectors.counting()))
                        .entrySet().stream()
                        .max(Map.Entry.comparingByValue())
                        .map(Map.Entry::getKey)
                        .orElse("Unknown");

                for (Map<String, String> r : rows) {
                    String v = norm(r.get(col));
                    if (v == null) r.put(col, mode);
                    else r.put(col, v);
                }
            }
        }
    }

    private static void standardizeFirstK(double[][] X, int k) {
        if (k <= 0) return;

        int n = X.length;
        double[] mean = new double[k];
        double[] var = new double[k];

        for (int j = 0; j < k; j++) {
            double sum = 0;
            for (int i = 0; i < n; i++) sum += X[i][j];
            mean[j] = sum / n;

            double ss = 0;
            for (int i = 0; i < n; i++) {
                double d = X[i][j] - mean[j];
                ss += d * d;
            }
            var[j] = ss / n;
        }

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                double std = Math.sqrt(var[j] + 1e-12);
                X[i][j] = (X[i][j] - mean[j]) / std;
            }
        }
    }
}