/*
 * detector.js - the CANGuard forward pass, in JavaScript.
 *
 * This is a line-for-line transliteration of src/canguard.c: same z-score,
 * same 8 tanh hidden units, same sigmoid output. It exists only to demonstrate
 * the model in a browser - the shipped engine is the C file.
 */

(function (root, factory) {
    if (typeof module !== "undefined" && module.exports) {
        module.exports = factory();
    } else {
        root.createDetector = factory();
    }
})(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    function createDetector(model) {
        var nFeat = model.nFeat;
        var nHid = model.nHid;
        var mean = model.mean;
        var std = model.std;
        var W1 = model.W1;
        var B1 = model.B1;
        var W2 = model.W2;
        var B2 = model.B2;

        /* x' = (x - mean) / std, per signal. */
        function normalise(raw) {
            var out = new Array(nFeat);
            for (var i = 0; i < nFeat; i++)
                out[i] = (raw[i] - mean[i]) / std[i];
            return out;
        }

        /* 8 hidden tanh units, then one sigmoid output. */
        function forward(x) {
            var hidden = new Array(nHid);
            var j, i, sum, logit;

            for (j = 0; j < nHid; j++) {
                sum = B1[j];
                for (i = 0; i < nFeat; i++)
                    sum += W1[j][i] * x[i];
                hidden[j] = Math.tanh(sum);
            }

            logit = B2;
            for (j = 0; j < nHid; j++)
                logit += W2[j] * hidden[j];

            return {
                p: 1 / (1 + Math.exp(-logit)),
                hidden: hidden,
                logit: logit
            };
        }

        function predict(raw) {
            var z = normalise(raw);
            var r = forward(z);
            return { p: r.p, z: z, hidden: r.hidden, logit: r.logit };
        }

        /* Confusion matrix, metrics and the confidence spread over a frame list. */
        function evaluate(frames, threshold) {
            if (threshold === undefined) threshold = 0.5;

            var tp = 0, fp = 0, fn = 0, tn = 0;
            var spread = { cold: 0, low: 0, warm: 0, hot: 0 };
            var confidentMisses = 0;

            for (var k = 0; k < frames.length; k++) {
                var f = frames[k];
                var raw = [f[0], f[1], f[2], f[3], f[4]];
                var label = f[nFeat] > 0.5 ? 1 : 0;
                var p = predict(raw).p;
                var flagged = p >= threshold;

                if (p < 0.01) spread.cold++;
                else if (p < 0.5) spread.low++;
                else if (p < 0.99) spread.warm++;
                else spread.hot++;

                if (flagged && label) tp++;
                else if (flagged && !label) fp++;
                else if (!flagged && label) {
                    fn++;
                    if (p < 0.01) confidentMisses++;
                } else tn++;
            }

            var total = frames.length;
            var precision = tp + fp > 0 ? 100 * tp / (tp + fp) : 0;
            var recall = tp + fn > 0 ? 100 * tp / (tp + fn) : 0;

            return {
                total: total,
                flagged: tp + fp,
                tp: tp, fp: fp, fn: fn, tn: tn,
                accuracy: 100 * (tp + tn) / total,
                precision: precision,
                recall: recall,
                f1: precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0,
                spread: spread,
                confidentMisses: confidentMisses
            };
        }

        return {
            normalise: normalise,
            forward: forward,
            predict: predict,
            evaluate: evaluate,
            model: model
        };
    }

    return createDetector;
});
