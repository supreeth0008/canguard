/*
 * CANGuard - edge anomaly detection for automotive CAN telemetry.
 *
 * Reads a CSV of CAN frames, z-scores five signals, runs a tiny neural
 * network whose weights were trained offline in Python (src/model.h), and
 * flags frames whose fault probability crosses a threshold.
 *
 * No ML framework, no heap allocation per frame, no network call:
 * this is the shape inference code takes on an ECU or a gateway.
 *
 * Build:  make
 * Run:    ./canguard data/test.csv [threshold]
 */

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"

#define DEFAULT_THRESHOLD 0.5
#define LINE_LEN 512
#define MAX_ALERTS_SHOWN 15

static const char *FEATURE_NAMES[MODEL_N_FEAT] = {
    "engine_rpm", "vehicle_speed_kph", "coolant_temp_c",
    "battery_voltage_v", "throttle_pct"
};

typedef struct {
    long tp, tn, fp, fn;
} Confusion;

/* Parse one CSV row: MODEL_N_FEAT numbers + a 0/1 label. Header rows fail. */
static int parse_row(char *line, double *feat, int *label)
{
    char *tok;
    char *end;
    int col = 0;

    for (tok = strtok(line, ",\r\n"); tok != NULL; tok = strtok(NULL, ",\r\n")) {
        double v;
        if (col > MODEL_N_FEAT)
            return -1;
        errno = 0;
        v = strtod(tok, &end);
        if (end == tok || errno != 0)
            return -1;
        if (col < MODEL_N_FEAT)
            feat[col] = v;
        else
            *label = (v > 0.5) ? 1 : 0;
        col++;
    }
    return (col == MODEL_N_FEAT + 1) ? 0 : -1;
}

/* x -> 8 tanh hidden units -> logit -> sigmoid = P(fault). */
static double forward(const double *feat)
{
    double hidden[MODEL_N_HID];
    double logit = B2;
    int j, i;

    for (j = 0; j < MODEL_N_HID; j++) {
        double sum = B1[j];
        for (i = 0; i < MODEL_N_FEAT; i++)
            sum += W1[j][i] * feat[i];
        hidden[j] = tanh(sum);
    }
    for (j = 0; j < MODEL_N_HID; j++)
        logit += W2[j] * hidden[j];

    return 1.0 / (1.0 + exp(-logit));
}

static void zscore(const double *raw, double *out)
{
    int i;
    for (i = 0; i < MODEL_N_FEAT; i++)
        out[i] = (raw[i] - FEAT_MEAN[i]) / FEAT_STD[i];
}

int main(int argc, char **argv)
{
    const char *path = "data/test.csv";
    double threshold = DEFAULT_THRESHOLD;
    double raw[MODEL_N_FEAT];
    char line[LINE_LEN];
    FILE *fp;
    Confusion c = {0, 0, 0, 0};
    long frames = 0, flagged = 0, shown = 0;
    long band[4] = {0, 0, 0, 0};   /* p<0.01, 0.01-0.5, 0.5-0.99, >0.99 */
    double accuracy, precision, recall, f1;

    if (argc > 1)
        path = argv[1];
    if (argc > 2)
        threshold = atof(argv[2]);

    fp = fopen(path, "r");
    if (fp == NULL) {
        fprintf(stderr, "canguard: cannot open %s\n", path);
        return 1;
    }

    printf("CANGuard  |  5 signals -> %d tanh units -> fault probability\n",
           MODEL_N_HID);
    printf("model: trained offline in Python, exported to src/model.h\n");
    printf("file:  %s   threshold: %.2f\n\n", path, threshold);

    while (fgets(line, sizeof line, fp) != NULL) {
        int label = 0;
        double p, normed[MODEL_N_FEAT];

        if (parse_row(line, raw, &label) != 0)
            continue;                    /* header or malformed row */

        frames++;
        zscore(raw, normed);
        p = forward(normed);

        band[(p < 0.01) ? 0 : (p < 0.5) ? 1 : (p < 0.99) ? 2 : 3]++;

        if (p >= threshold) {
            flagged++;
            if (label == 1)
                c.tp++;
            else
                c.fp++;
            if (shown < MAX_ALERTS_SHOWN) {
                printf("ALERT p=%.3f | %s=%.1f %s=%.1f %s=%.1f %s=%.2f %s=%.1f | %s\n",
                       p,
                       FEATURE_NAMES[0], raw[0], FEATURE_NAMES[1], raw[1],
                       FEATURE_NAMES[2], raw[2], FEATURE_NAMES[3], raw[3],
                       FEATURE_NAMES[4], raw[4],
                       label ? "true fault" : "false alarm");
                shown++;
            }
        } else if (label == 1) {
            c.fn++;
        } else {
            c.tn++;
        }
    }
    fclose(fp);

    if (frames == 0) {
        fprintf(stderr, "canguard: no usable rows in %s\n", path);
        return 1;
    }

    accuracy  = 100.0 * (double)(c.tp + c.tn) / (double)frames;
    precision = (c.tp + c.fp) ? 100.0 * (double)c.tp / (double)(c.tp + c.fp) : 0.0;
    recall    = (c.tp + c.fn) ? 100.0 * (double)c.tp / (double)(c.tp + c.fn) : 0.0;
    f1        = (precision + recall > 0.0)
                ? 2.0 * precision * recall / (precision + recall) : 0.0;

    printf("\n--- report -------------------------------------------------\n");
    printf("frames analysed   : %ld\n", frames);
    printf("frames flagged    : %ld\n", flagged);
    printf("confusion matrix  : TP %ld  FP %ld  FN %ld  TN %ld\n",
           c.tp, c.fp, c.fn, c.tn);
    printf("accuracy          : %.2f%%\n", accuracy);
    printf("precision         : %.2f%%\n", precision);
    printf("recall            : %.2f%%\n", recall);
    printf("f1 score          : %.2f%%\n", f1);
    printf("\nconfidence spread : p<0.01: %ld   0.01-0.50: %ld   0.50-0.99: %ld   p>0.99: %ld\n",
           band[0], band[1], band[2], band[3]);
    printf("------------------------------------------------------------\n");

    return 0;
}
