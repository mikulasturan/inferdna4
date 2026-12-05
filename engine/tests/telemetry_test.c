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
  CHECK(h.p && strstr(h.p, "Recent requests") != NULL, "dashboard: the recent-requests table is on the page");
  sb_free(&h);
}

int main(void) {
  tel_set_clock(fake_clock, NULL);
  test_idle();
  test_completed();
  test_states();
  test_outcomes();
  test_rollover();
  test_dashboard();
  if (fails) fprintf(stderr, "%d FAILURES\n", fails);
  return fails != 0;
}
