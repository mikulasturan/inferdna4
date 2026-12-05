/* telemetry_test.c -- the telemetry module (src/telemetry.h) with the pinned
 * /metrics parser, no model, no port, no HTTP: an idle server reports the
 * pinned field types and nulls, the session rate is output tokens divided by
 * decode seconds from a positive totals.decode_ms, and the emitted JSON holds
 * no NaN or infinity. Built by the Makefile test rule and build-win.sh test. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/json.h"
#include "../src/telemetry.h"

static int fails;
#define CHECK(c, msg)                                     \
  do {                                                    \
    if (!(c)) fprintf(stderr, "FAIL %s\n", msg), fails++; \
    else printf("ok   %s\n", msg);                        \
  } while (0)

/* ---- the scripted clock: every reading comes from here ---- */
static double clk_mono;
static long clk_wall;
static void fake_clock(void *ctx, double *mono_s, long *wall_s) {
  (void)ctx;
  if (mono_s) *mono_s = clk_mono;
  if (wall_s) *wall_s = clk_wall;
}
/* a server start: uptime 0, a fixed wall clock, the context the operator set */
static void restart(uint32_t ctx_tokens, double at_mono, long at_wall) {
  clk_mono = at_mono;
  clk_wall = at_wall;
  tel_start(ctx_tokens);
}
static void clk(double mono, long wall) { /* the clock moves: time passes */
  clk_mono = mono;
  clk_wall = wall;
}

/* ---- the pinned parser: .get with an object default, requests[0] newest ---- */
static const jval *m_obj(const jval *o, const char *key) {
  const jval *v = o ? json_get(o, key) : NULL;
  return v && v->t == J_OBJ ? v : NULL;
}
static const jval *m_arr(const jval *o, const char *key) {
  const jval *v = o ? json_get(o, key) : NULL;
  return v && v->t == J_ARR ? v : NULL;
}
static const char *m_str(const jval *o, const char *key) {
  const jval *v = o ? json_get(o, key) : NULL;
  return v && v->t == J_STR ? v->str : NULL;
}
static double m_num(const jval *o, const char *key) { /* 0 when absent or null (the parser's .get default) */
  const jval *v = o ? json_get(o, key) : NULL;
  return v && v->t == J_NUM ? v->num : 0.0;
}
static int m_is_null(const jval *o, const char *key) {
  const jval *v = o ? json_get(o, key) : NULL;
  return v && v->t == J_NULL;
}

/* The snapshot, parsed; NULL (with *err set) if the emitted JSON is not an object. */
static jval *poll_metrics(char *err, size_t errn) {
  sbuf b = {0};
  tel_metrics(&b);
  jval *m = json_parse(b.p, b.n, err, errn);
  if (!m) fprintf(stderr, "  metrics did not parse: %s\n%s\n", err, b.p);
  else if (m->t != J_OBJ) {
    fprintf(stderr, "  metrics is not an object\n%s\n", b.p);
    json_free(m), m = NULL;
  }
  sb_free(&b);
  return m;
}
/* the session speed the pinned parser derives, 0 when it derives none */
static double session_rate(const jval *totals) {
  const double out = m_num(totals, "output_tokens"), ms = m_num(totals, "decode_ms");
  if (!out || !ms) return 0.0;
  return floor(out / (ms / 1000.0) * 10.0 + 0.5) / 10.0; /* round(x, 1) */
}
static int no_nan_inf(const char *s) {
  for (const char *p = s; *p; p++)
    if (!strncmp(p, "nan", 3) || !strncmp(p, "inf", 3) || !strncmp(p, "NaN", 3) || !strncmp(p, "Inf", 3)) return 0;
  return 1;
}

/* ---- the feed a finished request leaves behind (engine-side values) ---- */
static void terminal(tel_status st, int measured, uint32_t prompt, uint32_t cached, uint32_t out_tok, uint32_t n_out, uint32_t steps, double decode_ms) {
  tel_term t = {.status = st, .measured = measured, .prompt_tokens = prompt, .cached_tokens = cached, .output_tokens = out_tok, .n_out = n_out, .steps = steps,
                .decode_ms = decode_ms};
  tel_terminal(&t);
}
/* a whole request at the current clock: admitted, dequeued, decoded, finished */
static void run(uint32_t prompt, uint32_t cached, uint32_t out_tok, uint32_t n_out, uint32_t steps, double decode_ms) {
  tel_admit();
  tel_dequeue();
  tel_generating();
  terminal(TEL_DONE, 1, prompt, cached, out_tok, n_out, steps, decode_ms);
}

static void test_idle(void) {
  char err[128] = "";
  restart(8192, 1000.0, 1700000000L);
  jval *m = poll_metrics(err, sizeof err);
  CHECK(m != NULL, "idle: /metrics is a JSON object");
  if (!m) return;
  const jval *live = m_obj(m, "live"), *totals = m_obj(m, "totals"), *ie = m_obj(m, "ie_serve");
  const jval *reqs = m_arr(m, "requests");
  CHECK(live && totals && reqs && ie, "idle: live, totals, requests and ie_serve are present");
  CHECK(m_str(live, "state") && !strcmp(m_str(live, "state"), "idle"), "idle before the first request: live.state is \"idle\"");
  CHECK(m_is_null(live, "tok_s"), "idle: live.tok_s is null (no active decode)");
  const jval *ots = json_get(m, "totals") ? json_get(json_get(m, "totals"), "output_tokens") : NULL;
  const jval *dms = json_get(m, "totals") ? json_get(json_get(m, "totals"), "decode_ms") : NULL;
  CHECK(ots && ots->t == J_NUM && ots->num == 0.0, "idle: totals.output_tokens starts at 0");
  CHECK(dms && dms->t == J_NUM && dms->num == 0.0, "idle: totals.decode_ms starts at 0");
  CHECK(reqs && reqs->kid == NULL, "idle: requests starts as []");
  CHECK(session_rate(totals) == 0.0, "idle: no session rate before any decoded token");
  CHECK(m_num(ie, "requests_total") == 0.0 && m_num(ie, "prompt_tokens_total") == 0.0 && m_num(ie, "cached_tokens_total") == 0.0,
        "idle: lifetime request and token counters start at 0");
  CHECK(m_num(ie, "queue_depth") == 0.0, "idle: queue_depth 0");
  CHECK(m_num(ie, "context_tokens") == 8192.0, "idle: context_tokens is the configured context");
  CHECK(m_is_null(ie, "cache_hit_rate"), "idle: cache_hit_rate is null with no prompt tokens");
  const jval *up = json_get(m, "ie_serve") ? json_get(json_get(m, "ie_serve"), "uptime_s") : NULL;
  CHECK(up && up->t == J_NUM && up->num >= 0.0, "idle: uptime_s is a nonnegative number");
  CHECK(m_is_null(ie, "experts_in_vram"), "idle: experts_in_vram is null while H38 telemetry is off");
  sbuf raw = {0};
  tel_metrics(&raw);
  CHECK(no_nan_inf(raw.p), "idle: the emitted JSON contains no NaN or infinity");
  sb_free(&raw);
  json_free(m);
}

static void test_completed(void) {
  char err[128] = "";
  restart(8192, 100.0, 1700000000L);
  tel_admit(); /* queued at uptime 0 */
  clk(105.5, 1700000005L);
  tel_dequeue(); /* 5.5 s of queue wait, which the row must not count */
  tel_generating();
  clk(106.7, 1700000007L);
  terminal(TEL_DONE, 1, 512, 200, 64, 80, 40, 1000.0); /* 64 output tokens in 1000 ms of decode, 40 speculative steps */
  jval *m = poll_metrics(err, sizeof err);
  CHECK(m != NULL, "completed: /metrics is a JSON object");
  if (!m) return;
  const jval *live = m_obj(m, "live"), *totals = m_obj(m, "totals"), *ie = m_obj(m, "ie_serve");
  const jval *reqs = m_arr(m, "requests");
  CHECK(m_str(live, "state") && !strcmp(m_str(live, "state"), "idle"), "completed: live.state is back to \"idle\" after the request");
  CHECK(reqs && reqs->kid && !reqs->kid->next, "completed: requests holds exactly the one terminal row");
  const jval *r = reqs ? reqs->kid : NULL; /* requests[0]: what the pinned parser reads as the newest */
  CHECK(r && r->t == J_OBJ, "completed: requests[0] is an object");
  if (r) {
    const jval *e = json_get(r, "ended_at_s");
    CHECK(e && e->t == J_NUM && e->num == floor(e->num) && e->num == 1700000007.0, "completed: ended_at_s is the integer Unix second of termination");
    CHECK(m_str(r, "status") && !strcmp(m_str(r, "status"), "completed"), "completed: status is \"completed\"");
    CHECK(m_num(r, "duration_ms") == 1200.0, "completed: duration_ms is dequeue to termination, excluding the queue wait");
    CHECK(m_num(r, "prompt_tokens") == 512.0 && m_num(r, "cached_tokens") == 200.0 && m_num(r, "output_tokens") == 64.0,
          "completed: the row reports the prompt, cache-reused and output token counts");
    const jval *pt = json_get(r, "prompt_tokens"), *ot = json_get(r, "output_tokens");
    CHECK(pt && pt->t == J_NUM && pt->num == floor(pt->num) && ot && ot->num == floor(ot->num), "completed: the token counts are integers");
    CHECK(m_num(r, "decode_tok_s") == 64.0, "completed: decode_tok_s is output tokens divided by decode seconds");
    CHECK(m_num(r, "speculative_tokens_per_step") == 2.0, "completed: speculative_tokens_per_step is engine output tokens divided by steps");
  }
  CHECK(m_num(totals, "output_tokens") == 64.0 && m_num(totals, "decode_ms") == 1000.0, "completed: totals aggregate the terminal request");
  CHECK(session_rate(totals) == 64.0, "completed: the pinned session rate is output tokens per decode second from a positive decode_ms");
  CHECK(m_num(ie, "requests_total") == 1.0, "completed: requests_total counts the admitted request once");
  CHECK(m_num(ie, "prompt_tokens_total") == 512.0 && m_num(ie, "cached_tokens_total") == 200.0, "completed: lifetime token totals aggregate it");
  const jval *chr = json_get(m, "ie_serve") ? json_get(json_get(m, "ie_serve"), "cache_hit_rate") : NULL;
  CHECK(chr && chr->t == J_NUM && fabs(chr->num - 200.0 / 512.0) < 1e-3, "completed: cache_hit_rate is cached divided by prompt tokens");
  CHECK(m_num(ie, "queue_depth") == 0.0, "completed: queue_depth 0 with nothing waiting");
  CHECK(fabs(m_num(ie, "uptime_s") - 6.7) < 0.06, "completed: uptime_s is monotonic seconds since startup");
  sbuf raw = {0};
  tel_metrics(&raw);
  CHECK(no_nan_inf(raw.p), "completed: the emitted JSON contains no NaN or infinity");
  sb_free(&raw);
  json_free(m);
}

/* one poll that only asks for the model state */
static void check_state(const char *want, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const char *st = m ? m_str(m_obj(m, "live"), "state") : NULL;
  const int ok = m && st && !strcmp(st, want);
  CHECK(ok, msg);
  if (!ok && st) fprintf(stderr, "  state is \"%s\", not \"%s\"\n", st, want);
  json_free(m);
}
static void check_ie_num(const char *key, double want, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const double got = m ? m_num(m_obj(m, "ie_serve"), key) : -1.0;
  CHECK(m && got == want, msg);
  if (m && got != want) fprintf(stderr, "  ie_serve.%s is %.0f, not %.0f\n", key, got, want);
  json_free(m);
}

static void test_states(void) {
  restart(4096, 50.0, 1700000100L);
  check_state("idle", "states: idle before the first request");
  tel_admit(); /* A arrives while the server is idle */
  check_state("queued", "states: a waiting request shows as \"queued\"");
  check_ie_num("queue_depth", 1.0, "states: the waiting request counts in queue_depth");
  tel_dequeue();
  check_state("reading", "states: the active request reads (input prep and prefill)");
  check_ie_num("queue_depth", 0.0, "states: the active request is not waiting (queue_depth excludes it)");
  tel_admit(), tel_admit(); /* B and C queue behind it */
  check_state("reading", "states: an active request outranks the waiting ones");
  check_ie_num("queue_depth", 2.0, "states: queue depth shows alongside active work");
  tel_generating(); /* the decode boundary */
  check_state("generating", "states: the decode boundary makes the active request generating");
  check_ie_num("queue_depth", 2.0, "states: queue depth survives the decode boundary");
  terminal(TEL_DONE, 1, 100, 0, 10, 0, 0, 50.0); /* A finishes */
  check_state("queued", "states: with the active request gone, a waiter shows as \"queued\"");
  check_ie_num("queue_depth", 2.0, "states: the two waiters still count after A ends");
  tel_dequeue(); /* B: the client is gone by the time the engine takes it */
  terminal(TEL_CANCELLED, 0, 0, 0, 0, 0, 0, 0);
  check_state("queued", "states: a cancelled request leaves the waiter visible as \"queued\"");
  tel_dequeue(); /* C fails */
  terminal(TEL_ERROR, 1, 80, 0, 5, 0, 0, 20.0);
  check_state("error", "states: the latest terminal outcome being an error shows as \"error\"");
  check_ie_num("queue_depth", 0.0, "states: nothing waits after the last request ends");
  tel_admit();
  tel_dequeue();
  terminal(TEL_CANCELLED, 1, 90, 10, 7, 0, 0, 30.0); /* a cancellation replaces the error */
  check_state("idle", "states: a later cancellation clears the error");
  tel_admit();
  tel_dequeue();
  terminal(TEL_ERROR, 1, 70, 0, 0, 0, 0, 5.0);
  check_state("error", "states: a new failure shows as \"error\" again");
  tel_admit();
  tel_dequeue();
  terminal(TEL_DONE, 1, 60, 0, 4, 0, 0, 10.0); /* a completion replaces it too */
  check_state("idle", "states: a later completion clears the error");
  check_ie_num("requests_total", 6.0, "states: one lifetime count per admitted request, polls and outcomes aside");
  check_ie_num("queue_depth", 0.0, "states: queue depth returns to 0 when the queue empties");
}

/* ---- ticket 3: one poll of one live field of a sub-object ---- */
/* want < 0: any nonnegative number passes (the field's type and range, not its value) */
static void check_num(const char *obj, const char *key, double want, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const jval *o = m_obj(m, obj), *v = o ? json_get(o, key) : NULL;
  const int ok = v && v->t == J_NUM && (want < 0 ? v->num >= 0.0 : fabs(v->num - want) <= 1e-3);
  CHECK(ok, msg);
  if (!ok) fprintf(stderr, "  %s.%s is %s\n", obj, key, v && v->t == J_NUM ? "" : "not a number");
  json_free(m);
}
static void check_null(const char *obj, const char *key, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const int ok = m && m_is_null(m_obj(m, obj), key);
  CHECK(ok, msg);
  if (!ok) fprintf(stderr, "  %s.%s is not null\n", obj, key);
  json_free(m);
}

/* ---- ticket 4: the H38 outer expert cache the engine measured ---- */
/* what the engine thread publishes at model readiness and at request termination */
static void h38_on(uint32_t layers, uint32_t slots, uint64_t alloc, uint64_t hits, uint64_t misses, uint64_t dma, uint64_t waves, uint64_t subs) {
  const tel_h38 h = {.on = 1, .layers = layers, .slots_per_layer = slots, .allocated_bytes = alloc, .hits = hits, .misses = misses,
                     .dma_bytes = dma, .waves = waves, .subbatches = subs};
  tel_h38_publish(&h);
}
static void h38_off(void) { /* a CPU run (no H38 at all), or H38 disabled */
  const tel_h38 h = {0};
  tel_h38_publish(&h);
}
/* want < 0: any nonnegative number (the field's type and range, not its value) */
static void check_h38(const char *key, double want, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const jval *e = m_obj(m_obj(m, "ie_serve"), "experts_in_vram"), *v = e ? json_get(e, key) : NULL;
  const int ok = v && v->t == J_NUM && (want < 0 ? v->num >= 0.0 : fabs(v->num - want) <= 1e-4);
  CHECK(ok, msg);
  if (!ok) fprintf(stderr, "  experts_in_vram.%s is %s\n", key, v && v->t == J_NUM ? "another number" : "not a number");
  json_free(m);
}
static void check_h38_null(const char *key, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const jval *e = m_obj(m_obj(m, "ie_serve"), "experts_in_vram"), *v = e ? json_get(e, key) : NULL;
  const int ok = e && v && v->t == J_NULL;
  CHECK(ok, msg);
  if (!ok) fprintf(stderr, "  experts_in_vram.%s is not null\n", key);
  json_free(m);
}
/* is the whole section null (CPU, H38 disabled, or never published)? */
static void check_h38_section(int want_null, const char *msg) {
  char err[128] = "";
  jval *m = poll_metrics(err, sizeof err);
  const jval *ie = m_obj(m, "ie_serve"), *e = ie ? json_get(ie, "experts_in_vram") : NULL;
  const int ok = e && (want_null ? e->t == J_NULL : e->t == J_OBJ);
  CHECK(ok, msg);
  if (!ok) fprintf(stderr, "  experts_in_vram is %s\n", e ? (e->t == J_NULL ? "null" : e->t == J_OBJ ? "an object" : "not an object or null") : "absent");
  json_free(m);
}

/* The outer expert cache as the engine reported it: the live shape and the
 * lifetime counters, hit rate over all lookups; disabled or a CPU run reports
 * the whole section unavailable, never zeros. */
static void test_h38(void) {
  restart(8192, 700.0, 1700000900L);
  check_h38_section(1, "h38: the section is null before the engine ever publishes it");
  h38_off();
  check_h38_section(1, "h38: a disabled cache (or a CPU run) reports the whole section null, not zeros");
  check_h38_section(1, "h38: the unavailable state is the experts_in_vram key being null, not absent");
  h38_on(12, 32, 507600000ULL, 0, 0, 0, 0, 0); /* enabled, no lookup yet */
  check_h38_section(0, "h38: an enabled cache reports an object of its own values");
  check_h38("layers", 12.0, "h38: layers is the number of cached outer layers");
  check_h38("slots_per_layer", 32.0, "h38: slots_per_layer is slots per layer, not in total");
  check_h38("allocated_bytes", 507600000.0, "h38: allocated_bytes is the expert-slab allocation");
  check_h38("hits", -1.0, "h38: hits is a number even with no lookup yet");
  check_h38("misses", 0.0, "h38: an enabled cache that never looked up reports a measured zero, not null");
  check_h38("dma_bytes", 0.0, "h38: dma_bytes starts at a measured zero");
  check_h38("waves", 0.0, "h38: waves starts at a measured zero");
  check_h38("subbatches", 0.0, "h38: subbatches starts at a measured zero");
  check_h38_null("hit_rate", "h38: hit_rate is null before any lookup");
  h38_on(12, 32, 507600000ULL, 6000, 4000, 1099511627776ULL, 7, 21); /* 6000 hits of 10000 lookups, 1 GiB DMA */
  check_h38("hits", 6000.0, "h38: lifetime hits are the cache's own count");
  check_h38("misses", 4000.0, "h38: lifetime misses are the cache's own count");
  check_h38("hit_rate", 0.6, "h38: hit_rate is hits over hits plus misses");
  check_h38("dma_bytes", 1099511627776.0, "h38: dma_bytes counts the cache's own transfers in bytes");
  check_h38("waves", 7.0, "h38: waves is the cache's own count");
  check_h38("subbatches", 21.0, "h38: subbatches is the cache's own count");
  {
    sbuf raw = {0};
    tel_metrics(&raw);
    CHECK(strstr(raw.p, "\"dma_bytes\":1099511627776") != NULL, "h38: the byte and token counts are emitted as integers");
    CHECK(no_nan_inf(raw.p), "h38: the emitted JSON contains no NaN or infinity");
    sb_free(&raw);
  }
  h38_on(12, 32, 507600000ULL, 0, 5, 4096, 1, 1); /* only misses: a measured rate of zero */
  check_h38("hit_rate", 0.0, "h38: lookups that all missed report a hit rate of zero, not null");
  /* the snapshot changes nothing else: no count, no row, no live value */
  tel_admit();
  tel_dequeue();
  tel_prefill(1024, 2048);
  check_state("reading", "h38: publishing leaves the active request reading");
  check_ie_num("requests_total", 1.0, "h38: publishing does not count a request");
  check_num("ie_serve", "prompt_progress", 0.5, "h38: publishing does not disturb the live prompt progress");
  check_h38("waves", 1.0, "h38: the published snapshot survives the polls between two publishes");
  check_ie_num("requests_total", 1.0, "h38: polling the H38 section does not count a request");
  terminal(TEL_DONE, 1, 2048, 512, 40, 40, 0, 800.0);
  check_h38("waves", 1.0, "h38: a terminal outcome does not drop the H38 section");
  check_ie_num("requests_total", 1.0, "h38: the terminal row is the only request the counters hold");
  check_null("ie_serve", "prompt_progress", "h38: the live work still clears at the terminal, publish or not");
  h38_off(); /* the next termination publishes what the backend says now: H38 went away */
  check_h38_section(1, "h38: publishing the cache as off makes the section unavailable again");
  restart(4096, 780.0, 1700000980L);
  check_h38_section(1, "h38: a server restart clears the published section until readiness publishes it again");
}

/* A prompt of 2048 tokens, 512 of them restored from the prompt cache: prompt
 * progress credits the restored prefix, then advances at prefill boundaries. */
static void test_prompt_progress(void) {
  restart(8192, 200.0, 1700000400L);
  tel_admit();
  check_null("ie_serve", "prompt_progress", "prompt progress: null while a request only waits in the queue");
  tel_dequeue();
  check_null("ie_serve", "prompt_progress", "prompt progress: null while the final prompt length is unknown");
  tel_prefill(512, 2048); /* the checkpoint's 512 positions are ready, nothing computed again */
  check_num("ie_serve", "prompt_progress", 0.25, "prompt progress: the restored prefix counts before any new work");
  tel_prefill(1024, 2048); /* a chunk of the new prompt is prefilled */
  check_num("ie_serve", "prompt_progress", 0.5, "prompt progress: a prefill chunk boundary advances it");
  tel_prefill(2048, 2048);
  check_num("ie_serve", "prompt_progress", 1.0, "prompt progress: the whole prompt prefilled is 1");
  tel_prefill(9000, 2048); /* more ready than the prompt holds: clamped */
  check_num("ie_serve", "prompt_progress", 1.0, "prompt progress: clamped to 1");
  tel_prefill(300, 0); /* the final prompt length is not known: no fraction to report */
  check_null("ie_serve", "prompt_progress", "prompt progress: null again with an unknown final prompt length");
  tel_prefill(2048, 2048);
  tel_generating(); /* the decode boundary: prompt progress is a reading measure */
  check_null("ie_serve", "prompt_progress", "prompt progress: null while generating");
  terminal(TEL_DONE, 1, 2048, 512, 40, 40, 0, 800.0);
  check_null("ie_serve", "prompt_progress", "prompt progress: null once the request is over");
  sbuf raw = {0};
  tel_metrics(&raw);
  CHECK(no_nan_inf(raw.p), "prompt progress: the emitted JSON contains no NaN or infinity");
  sb_free(&raw);
}

/* Decoding an answer whose first token came at 301.0: live speed appears with
 * the first usable timed sample and averages since decode began. */
static void test_live_speed(void) {
  restart(4096, 300.0, 1700000500L);
  tel_admit();
  tel_dequeue();
  tel_prefill(1000, 1000);
  check_null("live", "tok_s", "live speed: null while reading (no decode running)");
  clk(301.0, 1700000501L);
  tel_generating(); /* the decode boundary: the first token came out */
  tel_decode(0);    /* no output token published yet */
  check_null("live", "tok_s", "live speed: null just after entering generating, with no output token yet");
  tel_decode(1); /* the same clock instant: zero measured decode time */
  check_null("live", "tok_s", "live speed: null with zero decode time");
  clk(301.0005, 1700000501L);
  tel_decode(1);
  check_null("live", "tok_s", "live speed: null for a decode time too small to measure speed by");
  clk(306.0, 1700000506L);
  tel_decode(25);
  check_num("live", "tok_s", 5.0, "live speed: 25 tokens 5 s after decode began is 5 tok/s");
  check_num("live", "tok_s", -1.0, "live speed: live.tok_s is a number once the decode has a timed sample");
  clk(307.0, 1700000507L);
  tel_decode(45);
  check_num("live", "tok_s", 7.5, "live speed: averaged since decode began, not the last batch alone");
  clk(320.0, 1700000520L); /* time passes with no new boundary: a poll reports the last published one */
  check_num("live", "tok_s", 7.5, "live speed: a poll derives nothing, it repeats the last published boundary");
  terminal(TEL_DONE, 1, 1000, 0, 45, 45, 0, 6000.0);
  check_null("live", "tok_s", "live speed: null once the request is over");
  tel_admit();
  tel_dequeue();
  check_null("live", "tok_s", "live speed: null for the next request while it reads");
  sbuf raw = {0};
  tel_metrics(&raw);
  CHECK(no_nan_inf(raw.p), "live speed: the emitted JSON contains no NaN or infinity");
  sb_free(&raw);
}

/* A 1024-token prompt in a 2048-token configured context, decoded with a
 * drafter: the verify room it holds back is not context used. */
static void test_context_fill(void) {
  restart(2048, 500.0, 1700000700L);
  tel_admit();
  tel_dequeue();
  check_null("ie_serve", "context_fill", "context fill: null while the progress basis is unknown");
  tel_prefill(320, 1024);
  check_num("ie_serve", "context_fill", 0.15625, "context fill: the prompt positions ready over the configured context");
  tel_prefill(1024, 1024); /* prefill done */
  check_num("ie_serve", "context_fill", 0.5, "context fill: the whole prompt after prefill, not only the new work");
  clk(501.0, 1700000701L);
  tel_generating();
  tel_decode(0);
  check_num("ie_serve", "context_fill", 0.5, "context fill: prompt only at the decode boundary");
  clk(502.0, 1700000702L);
  tel_decode(128);
  check_num("ie_serve", "context_fill", 0.5625, "context fill: prompt tokens plus the output tokens so far");
  { /* one poll: the denominator is ie_serve.context_tokens itself, verify room excluded (a room of 8 would move it) */
    char err[128] = "";
    jval *m = poll_metrics(err, sizeof err);
    const jval *ie = m_obj(m, "ie_serve");
    const double ctx = m_num(ie, "context_tokens"), fill = m_num(ie, "context_fill");
    CHECK(m && ctx == 2048.0 && fabs(fill - (1024.0 + 128.0) / ctx) < 1e-3 && fabs(fill - (1024.0 + 128.0 + 8.0) / (ctx - 8.0)) > 1e-3,
          "context fill: divided by the configured context, ignoring the speculative verify room");
    json_free(m);
  }
  clk(503.0, 1700000703L);
  tel_decode(1600); /* the context holds no more than this: fill would be 1.28 */
  check_num("ie_serve", "context_fill", 1.0, "context fill: clamped to 1");
  terminal(TEL_DONE, 1, 1024, 0, 1600, 1600, 0, 2000.0);
  check_null("ie_serve", "context_fill", "context fill: null after the request, never the retained cache");
  check_ie_num("context_tokens", 2048.0, "context fill: ie_serve.context_tokens keeps reporting the configured context");
}

/* The pinned live-field types mid-request: live.state is one of the four words, the
 * three measured live fields are null or a number, never a string or an object. */
static void test_live_field_types(void) {
  char err[128] = "";
  restart(4096, 700.0, 1700000900L);
  tel_admit();
  tel_dequeue();
  tel_prefill(64, 200);
  jval *m = poll_metrics(err, sizeof err);
  const jval *live = m_obj(m, "live"), *ie = m_obj(m, "ie_serve");
  const jval *prog = ie ? json_get(ie, "prompt_progress") : NULL, *fill = ie ? json_get(ie, "context_fill") : NULL;
  const char *st = m_str(live, "state");
  CHECK(st && (!strcmp(st, "idle") || !strcmp(st, "queued") || !strcmp(st, "reading") || !strcmp(st, "generating")),
        "field types: live.state is one of the four pinned words");
  CHECK(m_is_null(live, "tok_s"), "field types: live.tok_s is null before the decode has a timed sample");
  CHECK(prog && prog->t == J_NUM && prog->num >= 0.0 && prog->num <= 1.0, "field types: ie_serve.prompt_progress is a number in [0,1] while reading");
  CHECK(fill && fill->t == J_NUM && fill->num >= 0.0 && fill->num <= 1.0, "field types: ie_serve.context_fill is a number in [0,1] while reading");
  json_free(m);
  clk(701.0, 1700000901L);
  tel_generating();
  clk(702.0, 1700000902L);
  tel_decode(10);
  check_state("generating", "field types: live.state is generating while the model decodes");
  check_num("live", "tok_s", -1.0, "field types: live.tok_s is a nonnegative number while decoding");
  terminal(TEL_DONE, 1, 200, 0, 10, 10, 0, 1000.0);
}

static void test_outcomes(void) {
  char err[128] = "";
  restart(2048, 10.0, 1700000200L);
  /* a client found gone when the engine dequeued it: admitted and counted, nothing measured */
  tel_admit();
  tel_dequeue();
  terminal(TEL_CANCELLED, 0, 0, 0, 0, 0, 0, 0);
  /* cancelled in the middle: the work measured up to then is kept */
  tel_admit();
  tel_dequeue();
  tel_generating();
  terminal(TEL_CANCELLED, 1, 300, 128, 17, 17, 0, 250.0);
  /* an admitted request that failed before generating (vision preparation) */
  tel_admit();
  tel_dequeue();
  terminal(TEL_ERROR, 0, 0, 0, 0, 0, 0, 0);
  /* completed with no usable timing and no speculative step */
  tel_admit();
  tel_dequeue();
  terminal(TEL_DONE, 1, 50, 0, 5, 5, 0, 0);

  jval *m = poll_metrics(err, sizeof err);
  CHECK(m != NULL, "outcomes: /metrics is a JSON object");
  if (!m) return;
  const jval *totals = m_obj(m, "totals"), *ie = m_obj(m, "ie_serve");
  const jval *reqs = m_arr(m, "requests");
  int n = 0;
  for (const jval *r = reqs ? reqs->kid : NULL; r; r = r->next) n++;
  CHECK(n == 4, "outcomes: one terminal row per admitted request");
  const jval *rows[8] = {0};
  int i = 0;
  for (const jval *r = reqs ? reqs->kid : NULL; r && i < 8; r = r->next) rows[i++] = r;
  const jval *early = rows[3], *partial = rows[2], *failed = rows[1], *no_timing = rows[0]; /* newest first */
  CHECK(m_str(early, "status") && !strcmp(m_str(early, "status"), "cancelled") && m_is_null(early, "prompt_tokens") && m_is_null(early, "cached_tokens") &&
            m_is_null(early, "output_tokens") && m_is_null(early, "decode_tok_s") && m_is_null(early, "speculative_tokens_per_step"),
        "outcomes: early cancellation reports null tokens, speed and speculative rate for what was never measured");
  const jval *dur = early ? json_get(early, "duration_ms") : NULL;
  CHECK(dur && dur->t == J_NUM && dur->num >= 0.0, "outcomes: an early cancellation still has a duration_ms");
  CHECK(m_str(partial, "status") && !strcmp(m_str(partial, "status"), "cancelled") && m_num(partial, "prompt_tokens") == 300.0 &&
            m_num(partial, "cached_tokens") == 128.0 && m_num(partial, "output_tokens") == 17.0,
        "outcomes: a cancellation keeps the prompt, cached and output tokens measured so far");
  CHECK(m_num(partial, "decode_tok_s") == 68.0, "outcomes: a partial request still reports its decode speed");
  CHECK(m_is_null(partial, "speculative_tokens_per_step"), "outcomes: speculative_tokens_per_step is null when no step ran");
  CHECK(m_str(failed, "status") && !strcmp(m_str(failed, "status"), "error") && m_is_null(failed, "output_tokens"),
        "outcomes: an admitted non-transport failure is \"error\" with null token counts");
  CHECK(m_is_null(no_timing, "decode_tok_s") && m_is_null(no_timing, "speculative_tokens_per_step"),
        "outcomes: zero timing and zero steps give null decode_tok_s and null speculative_tokens_per_step");
  CHECK(m_num(totals, "output_tokens") == 22.0 && m_num(totals, "decode_ms") == 250.0,
        "outcomes: unmeasured rows add nothing; totals are the sum of the measured ones");
  CHECK(session_rate(totals) == floor(22.0 / 0.25 * 10.0 + 0.5) / 10.0, "outcomes: the session rate follows the measured decode time");
  CHECK(m_num(ie, "requests_total") == 4.0, "outcomes: requests_total counts all four admitted requests");
  CHECK(m_num(ie, "prompt_tokens_total") == 350.0 && m_num(ie, "cached_tokens_total") == 128.0,
        "outcomes: prompt and cached totals only aggregate measured rows");
  double after = m_num(ie, "requests_total");
  json_free(m);
  /* polls are not requests: reading the snapshot never counts (as auth, validation and queue-full rejections never admit) */
  for (int k = 0; k < 3; k++) {
    jval *p = poll_metrics(err, sizeof err);
    json_free(p);
  }
  check_ie_num("requests_total", after, "outcomes: telemetry polls do not count as requests");
  /* history and counters reset on restart */
  restart(2048, 40.0, 1700000204L);
  check_ie_num("requests_total", 0.0, "restart: lifetime counters reset");
  check_ie_num("queue_depth", 0.0, "restart: queue depth resets");
  {
    jval *p = poll_metrics(err, sizeof err);
    const jval *pr = p ? m_arr(p, "requests") : NULL;
    CHECK(pr && pr->kid == NULL, "restart: the request history resets");
    json_free(p);
  }
}

static void test_rollover(void) {
  char err[128] = "";
  restart(8192, 0.0, 1700000300L);
  for (int i = 0; i < 40; i++) { /* 40 admitted requests: 400 prompt tokens and 100 decode ms each */
    tel_admit();
    tel_dequeue();
    tel_generating();
    terminal(TEL_DONE, 1, 100, 10, (uint32_t)i, 4, 2, 100.0); /* the output token count marks the row */
  }
  jval *m = poll_metrics(err, sizeof err);
  CHECK(m != NULL, "rollover: /metrics is a JSON object");
  if (!m) return;
  const jval *totals = m_obj(m, "totals"), *ie = m_obj(m, "ie_serve");
  const jval *reqs = m_arr(m, "requests");
  int n = 0, ordered = 1;
  for (const jval *r = reqs ? reqs->kid : NULL; r; r = r->next) {
    const double expect = 39.0 - n; /* newest first: the last request first */
    if (m_num(r, "output_tokens") != expect) ordered = 0;
    n++;
  }
  CHECK(n == TEL_HISTORY, "rollover: requests keeps exactly the latest 32 rows");
  CHECK(ordered, "rollover: requests are newest first");
  CHECK(m_num(ie, "requests_total") == 40.0, "rollover: eviction does not change requests_total");
  CHECK(m_num(totals, "output_tokens") == 780.0 && m_num(ie, "prompt_tokens_total") == 4000.0 && m_num(ie, "cached_tokens_total") == 400.0 &&
            m_num(totals, "decode_ms") == 4000.0,
        "rollover: eviction does not change the lifetime totals");
  json_free(m);
}

static void test_dashboard(void) {
  sbuf h = {0};
  tel_dashboard(&h);
  CHECK(h.n > 200, "dashboard: the page is served as inline HTML");
  CHECK(h.p && strstr(h.p, "fetch('/metrics'") != NULL, "dashboard: it polls /metrics by a same-origin relative URL");
  CHECK(h.p && !strstr(h.p, "http://") && !strstr(h.p, "https://"), "dashboard: no external request, no build step");
  CHECK(h.p && !strstr(h.p, "<script src") && !strstr(h.p, "<link"), "dashboard: the assets are inline");
  CHECK(h.p && strstr(h.p, "no-store") != NULL, "dashboard: polls ask for a fresh no-store snapshot");
  CHECK(h.p && strstr(h.p, "1500") != NULL && strstr(h.p, "5000") != NULL, "dashboard: polls every 1.5 s with a 5 s timeout");
  CHECK(h.p && strstr(h.p, "\u2014") != NULL, "dashboard: unavailable values render as a dash");
  CHECK(h.p && strstr(h.p, "prompt_progress") != NULL && strstr(h.p, "context_fill") != NULL,
        "dashboard: the prompt-progress and context-fill bars read the live snapshot fields");
  CHECK(h.p && strstr(h.p, "live.tok_s") != NULL, "dashboard: the live decode speed reads live.tok_s");
  CHECK(h.p && strstr(h.p, "id='stale'") != NULL && strstr(h.p, "stale()") != NULL, "dashboard: a failed poll marks the snapshot disconnected");
  CHECK(h.p && strstr(h.p, "Recent requests") != NULL, "dashboard: the recent-requests table is on the page");
  CHECK(h.p && strstr(h.p, "experts_in_vram") != NULL, "dashboard: the H38 section reads the experts_in_vram snapshot field");
  CHECK(h.p && strstr(h.p, "H38") != NULL, "dashboard: the H38 expert-cache section is on the page");
  CHECK(h.p && strstr(h.p, "id='h_hits'") != NULL && strstr(h.p, "id='h_miss'") != NULL && strstr(h.p, "id='h_alloc'") != NULL,
        "dashboard: the H38 section has a place for the counters and the slab allocation");
  CHECK(h.p && strstr(h.p, "not in use") != NULL, "dashboard: an unavailable H38 section says so plainly");
  sb_free(&h);
}

int main(void) {
  tel_set_clock(fake_clock, NULL);
  test_idle();
  test_completed();
  test_states();
  test_prompt_progress();
  test_live_speed();
  test_context_fill();
  test_live_field_types();
  test_outcomes();
  test_rollover();
  test_h38();
  test_dashboard();
  if (fails) fprintf(stderr, "%d FAILURES\n", fails);
  return fails != 0;
}
