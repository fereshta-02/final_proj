package com.example.ml.eval;

public class Metrics {

    public record Report(double accuracy, int tn, int fp, int fn, int tp, double f1) {}

    public static Report classificationReport(int[] yTrue, int[] yPred) {
        int tn = 0, fp = 0, fn = 0, tp = 0;

        for (int i = 0; i < yTrue.length; i++) {
            int yt = yTrue[i];
            int yp = yPred[i];

            if (yt == 0 && yp == 0) tn++;
            else if (yt == 0 && yp == 1) fp++;
            else if (yt == 1 && yp == 0) fn++;
            else tp++;
        }

        double acc = (double) (tp + tn) / yTrue.length;

        double precision = (tp + fp) == 0 ? 0.0 : (double) tp / (tp + fp);
        double recall    = (tp + fn) == 0 ? 0.0 : (double) tp / (tp + fn);
        double f1 = (precision + recall) == 0 ? 0.0 : 2.0 * precision * recall / (precision + recall);

        return new Report(acc, tn, fp, fn, tp, f1);
    }
}
