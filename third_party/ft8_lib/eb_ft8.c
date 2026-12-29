/*
 * Ether Browser FT8 receive wrapper around ft8_lib (MIT, Copyright (c) 2018 Karlis Goba).
 * Receive only. Decodes one 15-second slot of 12 kHz mono audio, optionally
 * subtracting already decoded signals and decoding again (multi-pass).
 *
 * Exported:
 *   int eb_ft8_decode(const float* audio, int n, int passes, int max_candidates,
 *                     int min_score, eb_ft8_result* out, int max_out)
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <common/common.h>
#include <stdbool.h>

#include <ft8/decode.h>
#include <ft8/encode.h>
#include <ft8/message.h>
#include <ft8/constants.h>
#include <common/monitor.h>

#ifdef _WIN32
#define EB_EXPORT __declspec(dllexport)
#else
#define EB_EXPORT __attribute__((visibility("default")))
#endif

#define FS 12000
#define MAX_MSG 100

typedef struct {
    float freq_hz;
    float dt_sec;
    float score;
    float snr_db;      /* estimated from the subtracted amplitude; see Python notes */
    int pass;
    char text[64];
    unsigned char payload[10];
} eb_ft8_result;

static float gfsk_pulse_at(int n_spsym, float bt, int i) {
    float t = i / (float)n_spsym - 1.5f;
    float k = 5.336446f; /* pi * sqrt(2/log(2)) */
    return (erff(k * bt * (t + 0.5f)) - erff(k * bt * (t - 0.5f))) / 2;
}

/* Synthesize FT8 GFSK like ft8_lib demo/gen_ft8.c. 79*1920 samples, sin and cos. */
static void synth(const uint8_t* tones, float f0, float* os, float* oc) {
    const int nsps = 1920, nsym = 79;
    int n_wave = nsym * nsps;
    float* dphi = (float*)malloc(sizeof(float) * (n_wave + 2 * nsps));
    float* pulse = (float*)malloc(sizeof(float) * 3 * nsps);
    for (int i = 0; i < 3 * nsps; ++i) pulse[i] = gfsk_pulse_at(nsps, 2.0f, i);
    for (int i = 0; i < n_wave + 2 * nsps; ++i) dphi[i] = 2 * (float)M_PI * f0 / FS;
    float peak = 2 * (float)M_PI * 1.0f / nsps;
    for (int s = 0; s < nsym; ++s) {
        int ib = s * nsps;
        for (int j = 0; j < 3 * nsps; ++j) dphi[j + ib] += peak * tones[s] * pulse[j];
    }
    for (int j = 0; j < 2 * nsps; ++j) {
        dphi[j] += peak * pulse[j + nsps] * tones[0];
        dphi[j + nsym * nsps] += peak * pulse[j] * tones[nsym - 1];
    }
    float phi = 0;
    for (int k = 0; k < n_wave; ++k) {
        os[k] = sinf(phi);
        oc[k] = cosf(phi);
        phi = fmodf(phi + dphi[k + nsps], 2 * (float)M_PI);
    }
    int nramp = nsps / 8;
    for (int i = 0; i < nramp; ++i) {
        float env = (1 - cosf(2 * (float)M_PI * i / (2 * nramp))) / 2;
        os[i] *= env; os[n_wave - 1 - i] *= env;
        oc[i] *= env; oc[n_wave - 1 - i] *= env;
    }
    free(dphi);
    free(pulse);
}

/* Subtract one decoded signal: search small time/frequency offsets around the
 * candidate, fit amplitude and phase by correlation, subtract the best fit.
 * Returns the fitted amplitude (0 if nothing fitted). */
static float subtract_signal(float* x, int n, const unsigned char* payload, float f0, float t0) {
    uint8_t tones[79];
    ft8_encode(payload, tones);
    int len = 79 * 1920;
    float* s = (float*)malloc(sizeof(float) * len);
    float* c = (float*)malloc(sizeof(float) * len);
    double best = -1.0, ba = 0, bb = 0;
    int best_start = 0;
    float best_f = f0;
    for (int fi = -3; fi <= 3; ++fi) {
        float f = f0 + fi * 0.5f;
        synth(tones, f, s, c);
        for (int dt = -960; dt <= 960; dt += 40) {
            int start = (int)lrintf(t0 * FS) + dt;
            double cs = 0, cc = 0, ee = 0;
            int cnt = 0;
            for (int i = 0; i < len; ++i) {
                int k = start + i;
                if (k < 0 || k >= n) continue;
                cs += (double)x[k] * s[i];
                cc += (double)x[k] * c[i];
                ee += (double)s[i] * s[i];
                cnt++;
            }
            if (cnt < len / 2 || ee <= 0) continue;
            double a = cs / ee, b = cc / ee;
            double power = (a * a + b * b) * ee;
            if (power > best) { best = power; ba = a; bb = b; best_start = start; best_f = f; }
        }
    }
    float amp = 0;
    if (best > 0) {
        synth(tones, best_f, s, c);
        for (int i = 0; i < len; ++i) {
            int k = best_start + i;
            if (k < 0 || k >= n) continue;
            x[k] -= (float)(ba * s[i] + bb * c[i]);
        }
        amp = (float)sqrt(ba * ba + bb * bb);
    }
    free(s);
    free(c);
    return amp;
}

static int decode_pass(float* audio, int n, int pass, int max_cand, int min_score,
                       eb_ft8_result* out, int nout, int max_out, ftx_message_t* seen, int* nseen) {
    monitor_config_t cfg = {
        .f_min = 100, .f_max = 3300, .sample_rate = FS,
        .time_osr = 4, .freq_osr = 2, .protocol = FTX_PROTOCOL_FT8
    };
    monitor_t mon;
    monitor_init(&mon, &cfg);
    for (int pos = 0; pos + mon.block_size <= n; pos += mon.block_size)
        monitor_process(&mon, audio + pos);
    if (max_cand > 400) max_cand = 400;
    ftx_candidate_t* cands = (ftx_candidate_t*)calloc(max_cand, sizeof(ftx_candidate_t));
    int nc = ftx_find_candidates(&mon.wf, max_cand, cands, min_score);
    for (int i = 0; i < nc && nout < max_out; ++i) {
        ftx_message_t msg;
        ftx_decode_status_t st;
        if (!ftx_decode_candidate(&mon.wf, &cands[i], 30, &msg, &st)) continue;
        int dup = 0;
        for (int j = 0; j < *nseen; ++j)
            if (seen[j].hash == msg.hash && memcmp(seen[j].payload, msg.payload, 10) == 0) { dup = 1; break; }
        if (dup) continue;
        if (*nseen < MAX_MSG) seen[(*nseen)++] = msg;
        char text[FTX_MAX_MESSAGE_LENGTH];
        ftx_message_offsets_t offs;
        if (ftx_message_decode(&msg, NULL, text, &offs) != FTX_MESSAGE_RC_OK) continue;
        eb_ft8_result* r = &out[nout++];
        r->freq_hz = (mon.min_bin + cands[i].freq_offset + (float)cands[i].freq_sub / mon.wf.freq_osr) / mon.symbol_period;
        r->dt_sec = (cands[i].time_offset + (float)cands[i].time_sub / mon.wf.time_osr) * mon.symbol_period;
        r->score = cands[i].score;
        r->snr_db = 0;
        r->pass = pass;
        strncpy(r->text, text, sizeof(r->text) - 1);
        r->text[sizeof(r->text) - 1] = 0;
        memcpy(r->payload, msg.payload, 10);
    }
    free(cands);
    monitor_free(&mon);
    return nout;
}

EB_EXPORT int eb_ft8_decode(const float* audio, int n, int passes, int max_candidates,
                            int min_score, eb_ft8_result* out, int max_out) {
    float* work = (float*)malloc(sizeof(float) * n);
    memcpy(work, audio, sizeof(float) * n);
    ftx_message_t seen[MAX_MSG];
    int nseen = 0, nout = 0;
    if (passes < 1) passes = 1;
    for (int p = 0; p < passes; ++p) {
        int before = nout;
        nout = decode_pass(work, n, p, max_candidates, min_score, out, nout, max_out, seen, &nseen);
        if (p + 1 < passes) {
            if (nout == before && p > 0) break;
            for (int i = before; i < nout; ++i)
                subtract_signal(work, n, out[i].payload, out[i].freq_hz, out[i].dt_sec - 0.14f);
        }
    }
    free(work);
    return nout;
}

/* Generate a synthetic FT8 signal for tests: adds the message at f0 starting at t0 seconds. */
EB_EXPORT int eb_ft8_synth(const char* text, float f0, float t0, float amp, float* out, int n) {
    ftx_message_t msg;
    if (ftx_message_encode(&msg, NULL, text) != FTX_MESSAGE_RC_OK) return -1;
    uint8_t tones[79];
    ft8_encode(msg.payload, tones);
    int len = 79 * 1920;
    float* s = (float*)malloc(sizeof(float) * len);
    float* cq = (float*)malloc(sizeof(float) * len);
    synth(tones, f0, s, cq);
    free(cq);
    int start = (int)lrintf(t0 * FS);
    for (int i = 0; i < len; ++i) {
        int k = start + i;
        if (k >= 0 && k < n) out[k] += amp * s[i];
    }
    free(s);
    return 0;
}

EB_EXPORT float eb_ft8_subtract(float* x, int n, const unsigned char* payload, float f0, float t0) {
    return subtract_signal(x, n, payload, f0, t0);
}
