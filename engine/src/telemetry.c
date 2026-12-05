/* telemetry.c -- the bounded live telemetry state (src/telemetry.h): fed only
 * by the engine thread (plus admission), read by the /metrics poll renderer,
 * which copies a snapshot under the state mutex and serializes after
 * releasing it. Nothing here calls the backend, syncs the GPU or queues work. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "telemetry.h"

/* the active request's inference phase (spec: active first, then queued, then
 * the latest error, then idle); generating is reached at the decode boundary */
enum { PH_NONE = 0, PH_READ, PH_GEN };

/* one terminal request row: what /metrics reports newest first. NAN in a
   derived value means it was never measured, and the row shows a dash. */
typedef struct {
  long long ended_at_s; /* Unix seconds at termination */
  tel_status status;
  int measured; /* 0: never reached generation: all token and time values are null */
  double duration_ms; /* monotonic milliseconds from dequeue to termination */
  uint32_t prompt_tokens, cached_tokens, output_tokens;
  double decode_tok_s, spec_per_step; /* NAN: unmeasured */
} tel_row;

/* the /metrics render's snapshot of it: copied under the mutex, rendered after */
typedef struct {
  int phase, depth, n_rows;
  double uptime_s;
  uint32_t ctx, pf_done, pf_total; /* pf_total 0: the final prompt length is unknown */
  uint32_t out;                    /* output tokens so far */
  double live_tok_s;               /* the live decode speed (NAN: no usable sample) */
  uint64_t requests_total, prompt_tokens_total, cached_tokens_total, output_tokens_total;
  double decode_ms_total;
  tel_h38 h38;                     /* the outer expert cache the engine last published (on 0: none) */
  tel_row row[TEL_HISTORY]; /* newest first */
  int latest_error; /* the newest row is a failed request */
} tel_snap;

static pthread_mutex_t TM = PTHREAD_MUTEX_INITIALIZER;
static int T_STARTED, T_PHASE, T_DEPTH, T_N, T_HEAD; /* T_HEAD: the newest row */
static uint32_t T_CTX;
static uint32_t T_PF_DONE, T_PF_TOTAL; /* the active request's prefill work boundary (total 0: the final prompt length is unknown) */
static uint32_t T_OUT;                /* output tokens published at the last decode-batch boundary */
static double T_LIVE_TOKS; /* NAN: no usable live decode sample */
static double T_START_MONO, T_DEQ_MONO;
static uint64_t T_REQUESTS, T_PROMPT, T_CACHED, T_OUTPUT;
static double T_DECODE_MS;
static tel_row T_ROW[TEL_HISTORY];
static tel_h38 T_H38; /* the engine thread publishes what the H38 outer expert cache holds; polls only copy it */
static tel_clock T_CLOCK;
static void *T_CLOCK_CTX;

/* the module's clock (a scripted one in the tests) */
static void tel_now(double *mono_s, long *wall_s) {
  if (T_CLOCK) {
    T_CLOCK(T_CLOCK_CTX, mono_s, wall_s);
    return;
  }
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  if (mono_s) *mono_s = (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
  if (wall_s) *wall_s = (long)time(NULL);
}

void tel_set_clock(tel_clock fn, void *ctx) {
  pthread_mutex_lock(&TM);
  T_CLOCK = fn, T_CLOCK_CTX = ctx;
  pthread_mutex_unlock(&TM);
}

/* The active request's published live work (prefill progress, output tokens, decode
 * speed), back to nothing: a new request has no basis yet, and a finished one
 * reports no retained cache occupancy and no speed. */
static void tel_clear_live(void) {
  T_PF_DONE = T_PF_TOTAL = 0;
  T_OUT = 0, T_LIVE_TOKS = NAN;
}

void tel_start(uint32_t context_tokens) {
  double mono;
  tel_now(&mono, NULL);
  pthread_mutex_lock(&TM);
  T_STARTED = 1, T_PHASE = PH_NONE, T_DEPTH = 0, T_N = 0, T_HEAD = 0;
  T_CTX = context_tokens;
  tel_clear_live();
  T_START_MONO = mono, T_DEQ_MONO = 0.0;
  T_REQUESTS = T_PROMPT = T_CACHED = T_OUTPUT = 0;
  T_DECODE_MS = 0.0;
  T_H38 = (tel_h38){0}; /* until readiness publishes it again, the section is unavailable */
  pthread_mutex_unlock(&TM);
}

void tel_admit(void) {
  pthread_mutex_lock(&TM);
  T_REQUESTS++, T_DEPTH++;
  pthread_mutex_unlock(&TM);
}

void tel_dequeue(void) {
  double mono;
  tel_now(&mono, NULL);
  pthread_mutex_lock(&TM);
  if (T_DEPTH > 0) T_DEPTH--; /* the waiting count excludes the active request */
  T_PHASE = PH_READ, T_DEQ_MONO = mono;
  tel_clear_live();
  pthread_mutex_unlock(&TM);
}

void tel_generating(void) {
  /* The first output batch marks the decode boundary, before reply delivery. */
  pthread_mutex_lock(&TM);
  if (T_PHASE == PH_READ) T_PHASE = PH_GEN;
  pthread_mutex_unlock(&TM);
}

/* A prefill work boundary: the engine publishes it at its existing chunk
 * boundaries (periodic batches on CPU, never a lock per token), from the
 * restored prompt-cache position onwards. */
void tel_prefill(uint32_t done, uint32_t total) {
  pthread_mutex_lock(&TM);
  T_PF_DONE = done, T_PF_TOTAL = total;
  pthread_mutex_unlock(&TM);
}

#define TEL_SAMPLE_S 1e-3 /* the shortest decode time a live speed may average over */
/* Publish the engine-side duration, never time spent delivering the reply or
 * waiting for a poll. A short or untimed sample has no usable rate. */
void tel_decode(uint32_t out_tokens, double decode_s) {
  pthread_mutex_lock(&TM);
  if (T_PHASE == PH_READ) T_PHASE = PH_GEN;
  T_OUT = out_tokens;
  T_LIVE_TOKS = out_tokens && isfinite(decode_s) && decode_s >= TEL_SAMPLE_S ? (double)out_tokens / decode_s : NAN;
  pthread_mutex_unlock(&TM);
}

/* one terminal row, the lifetime counters and the clearing of the active
 * state, published together so a poll cannot double-count a finishing request */
void tel_terminal(const tel_term *t) {
  double mono;
  long wall;
  tel_now(&mono, &wall);
  pthread_mutex_lock(&TM);
  tel_row r;
  r.ended_at_s = (long long)wall;
  r.status = (t->status == TEL_CANCELLED || t->status == TEL_ERROR) ? t->status : TEL_DONE;
  r.measured = t->measured ? 1 : 0;
  r.duration_ms = T_DEQ_MONO > 0.0 && mono > T_DEQ_MONO ? (mono - T_DEQ_MONO) * 1e3 : 0.0;
  r.prompt_tokens = t->measured ? t->prompt_tokens : 0;
  r.cached_tokens = t->measured ? t->cached_tokens : 0;
  r.output_tokens = t->measured ? t->output_tokens : 0;
  r.decode_tok_s = t->measured && t->decode_ms > 0.0 && isfinite(t->decode_ms) ? (double)t->output_tokens / (t->decode_ms / 1e3) : NAN;
  r.spec_per_step = t->measured && t->steps ? (double)t->n_out / (double)t->steps : NAN;
  if (!isfinite(r.decode_tok_s) || r.decode_tok_s < 0.0) r.decode_tok_s = NAN;
  if (!isfinite(r.spec_per_step) || r.spec_per_step < 0.0) r.spec_per_step = NAN;
  T_HEAD = (T_HEAD + TEL_HISTORY - 1) % TEL_HISTORY; /* the newest row; eviction never changes the counters */
  T_ROW[T_HEAD] = r;
  if (T_N < TEL_HISTORY) T_N++;
  if (t->measured) {
    T_PROMPT += t->prompt_tokens, T_CACHED += t->cached_tokens, T_OUTPUT += t->output_tokens;
    if (t->decode_ms > 0.0 && isfinite(t->decode_ms)) T_DECODE_MS += t->decode_ms;
  }
  T_PHASE = PH_NONE, T_DEQ_MONO = 0.0;
  tel_clear_live(); /* a poll right after must not see the finished request's progress */
  pthread_mutex_unlock(&TM);
}

static void tel_snapshot(tel_snap *s) {
  double mono;
  tel_now(&mono, NULL);
  pthread_mutex_lock(&TM);
  memset(s, 0, sizeof *s);
  s->phase = T_STARTED ? T_PHASE : PH_NONE;
  s->depth = T_STARTED ? T_DEPTH : 0;
  s->ctx = T_CTX;
  s->pf_done = T_PF_DONE, s->pf_total = T_PF_TOTAL;
  s->out = T_OUT, s->live_tok_s = T_STARTED ? T_LIVE_TOKS : NAN;
  s->uptime_s = T_STARTED && mono > T_START_MONO ? mono - T_START_MONO : 0.0;
  s->requests_total = T_REQUESTS;
  s->prompt_tokens_total = T_PROMPT;
  s->cached_tokens_total = T_CACHED;
  s->output_tokens_total = T_OUTPUT;
  s->decode_ms_total = T_DECODE_MS;
  s->h38 = T_H38;
  for (int i = 0; i < T_N; i++) s->row[i] = T_ROW[(T_HEAD + i) % TEL_HISTORY]; /* newest first */
  s->n_rows = T_N;
  s->latest_error = T_N && T_ROW[T_HEAD].status == TEL_ERROR;
  pthread_mutex_unlock(&TM);
}

static const char *tel_state_str(const tel_snap *s) {
  if (s->phase == PH_READ) return "reading";
  if (s->phase == PH_GEN) return "generating";
  if (s->depth > 0) return "queued";
  if (s->latest_error) return "error";
  return "idle";
}
static void tel_json_num(sbuf *b, double v, const char *fmt) { /* a finite number, or null */
  if (isfinite(v) && v >= 0.0) sb_printf(b, fmt, v);
  else sb_puts(b, "null");
}
static double tel_clamp01(double v) { /* a fraction, capped at 1: the published work can pass the end of the prompt */
  return v > 1.0 ? 1.0 : v;
}
static void tel_json_u64(sbuf *b, uint64_t v) {
  char n[24];
  const int w = snprintf(n, sizeof n, "%llu", (unsigned long long)v);
  if (w > 0) sb_add(b, n, (size_t)w);
}
static const char *tel_status_str(tel_status st) {
  switch (st) {
  case TEL_CANCELLED: return "cancelled";
  case TEL_ERROR: return "error";
  default: return "completed";
  }
}
static void tel_json_row(sbuf *b, const tel_row *r) {
  sb_printf(b, "{\"ended_at_s\":%lld,\"status\":\"%s\",\"duration_ms\":%.1f,", r->ended_at_s, tel_status_str(r->status), r->duration_ms);
  if (r->measured)
    sb_printf(b, "\"prompt_tokens\":%u,\"cached_tokens\":%u,\"output_tokens\":%u", r->prompt_tokens, r->cached_tokens, r->output_tokens);
  else
    sb_puts(b, "\"prompt_tokens\":null,\"cached_tokens\":null,\"output_tokens\":null");
  sb_puts(b, ",\"decode_tok_s\":");
  tel_json_num(b, r->decode_tok_s, "%.1f");
  sb_puts(b, ",\"speculative_tokens_per_step\":");
  tel_json_num(b, r->spec_per_step, "%.2f");
  sb_puts(b, "}");
}

/* What the H38 outer expert cache holds now, published by the engine thread at
 * model readiness and at request termination: the reading itself is the backend's
 * (host-side counters, no GPU sync) and never a poll's, so the snapshot only
 * stores what was measured and changes no counter and no live value. */
void tel_h38_publish(const tel_h38 *h) {
  pthread_mutex_lock(&TM);
  T_H38 = *h;
  pthread_mutex_unlock(&TM);
}

void tel_metrics(sbuf *out) {
  tel_snap s;
  tel_snapshot(&s);
  sb_puts(out, "{\"live\":{\"state\":\"");
  sb_puts(out, tel_state_str(&s));
  sb_puts(out, "\",\"tok_s\":");
  tel_json_num(out, s.live_tok_s, "%.1f");
  sb_puts(out, "},\"totals\":{\"output_tokens\":");
  tel_json_u64(out, s.output_tokens_total);
  sb_puts(out, ",\"decode_ms\":");
  tel_json_num(out, s.decode_ms_total, "%.1f");
  sb_puts(out, "},\"requests\":[");
  for (int i = 0; i < s.n_rows; i++) {
    if (i) sb_puts(out, ",");
    tel_json_row(out, &s.row[i]);
  }
  sb_puts(out, "],\"ie_serve\":{\"requests_total\":");
  tel_json_u64(out, s.requests_total);
  sb_puts(out, ",\"prompt_tokens_total\":");
  tel_json_u64(out, s.prompt_tokens_total);
  sb_puts(out, ",\"cached_tokens_total\":");
  tel_json_u64(out, s.cached_tokens_total);
  sb_printf(out, ",\"queue_depth\":%d,\"context_tokens\":%u", s.depth, s.ctx);
  sb_puts(out, ",\"uptime_s\":");
  tel_json_num(out, s.uptime_s, "%.1f");
  sb_puts(out, ",\"cache_hit_rate\":");
  tel_json_num(out, s.prompt_tokens_total ? (double)s.cached_tokens_total / (double)s.prompt_tokens_total : NAN, "%.4f");
  const double prog = s.phase == PH_READ && s.pf_total ? tel_clamp01((double)s.pf_done / (double)s.pf_total) : NAN;
  const double fill = s.phase != PH_NONE && s.pf_total && s.ctx ? tel_clamp01(((double)s.pf_done + (double)s.out) / (double)s.ctx) : NAN;
  sb_puts(out, ",\"prompt_progress\":");
  tel_json_num(out, prog, "%.4f");
  sb_puts(out, ",\"context_fill\":");
  tel_json_num(out, fill, "%.4f");
  sb_puts(out, ",\"experts_in_vram\":");
  if (!s.h38.on) sb_puts(out, "null"); /* a CPU run, or H38 disabled: the whole section is unavailable */
  else { /* every value the cache measured, so a measured zero is a zero */
    sb_puts(out, "{\"layers\":");
    tel_json_u64(out, s.h38.layers);
    sb_puts(out, ",\"slots_per_layer\":");
    tel_json_u64(out, s.h38.slots_per_layer);
    sb_puts(out, ",\"allocated_bytes\":");
    tel_json_u64(out, s.h38.allocated_bytes);
    sb_puts(out, ",\"hits\":");
    tel_json_u64(out, s.h38.hits);
    sb_puts(out, ",\"misses\":");
    tel_json_u64(out, s.h38.misses);
    sb_puts(out, ",\"dma_bytes\":");
    tel_json_u64(out, s.h38.dma_bytes);
    sb_puts(out, ",\"waves\":");
    tel_json_u64(out, s.h38.waves);
    sb_puts(out, ",\"subbatches\":");
    tel_json_u64(out, s.h38.subbatches);
    sb_puts(out, ",\"hit_rate\":");
    const uint64_t lookups = s.h38.hits + s.h38.misses;
    tel_json_num(out, lookups ? (double)s.h38.hits / (double)lookups : NAN, "%.4f"); /* null before any lookup */
    sb_puts(out, "}");
  }
  sb_puts(out, "}}");
}

/* The /dashboard page: one self-contained file (inline CSS and JS, no build
 * step, no external request), polling its own origin. Values /metrics reports
 * as null render as a dash; the two bars are the live-progress fields, which
 * report null until the engine publishes them. */
void tel_dashboard(sbuf *out) {
  static const char *const page =
      "<!doctype html>\n"
      "<html lang='en'>\n"
      "<head>\n"
      "<meta charset='utf-8'>\n"
      "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
      "<title>ie-serve</title>\n"
      "<style>\n"
      ":root{color-scheme:light dark;--bg:#101318;--fg:#e8ebf0;--mut:#9aa4b2;--card:#1a1f27;--line:#2a323d;--ok:#4ac27f;--warn:#e0b341;--err:#e0655a}"
      "*{box-sizing:border-box}"
      "body{margin:0;padding:16px 20px 40px;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif}"
      "h1{font-size:17px;margin:0;font-weight:600}"
      "h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:26px 0 8px}"
      "header{display:flex;align-items:center;gap:14px;flex-wrap:wrap}"
      ".badge{padding:4px 12px;border-radius:99px;font-weight:600;font-size:13px;background:#232a34;border:1px solid var(--line)}"
      ".badge.reading,.badge.generating{color:#0e1a12;background:var(--ok);border-color:transparent}"
      ".badge.queued{color:#1b1608;background:var(--warn);border-color:transparent}"
      ".badge.error{color:#210c0a;background:var(--err);border-color:transparent}"
      "#stale{display:none;margin:12px 0 0;padding:8px 12px;border:1px solid var(--err);border-radius:8px;color:var(--err)}"
      "#stale.on{display:block}"
      "#h38off{display:none;margin:10px 0 0}"
      "#h38off.on{display:block}"
      ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:10px;margin-top:16px}"
      ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}"
      ".card b{display:block;font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}"
      ".card span{color:var(--mut);font-size:12px}"
      ".bar{height:8px;background:#232a34;border-radius:99px;overflow:hidden;margin:6px 0 10px}"
      ".bar i{display:block;height:100%;width:0;background:var(--ok)}"
      ".bl{display:flex;justify-content:space-between;align-items:baseline}"
      ".bl b{font-size:13px;font-weight:600;font-variant-numeric:tabular-nums}"
      "table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}"
      "th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}"
      "th{color:var(--mut);font-size:12px;font-weight:600}"
      "th:first-child,td:first-child{text-align:left}"
      ".completed{color:var(--ok)}.cancelled{color:var(--warn)}.error{color:var(--err)}"
      ".hint{color:var(--mut);font-size:12px;margin:8px 0 0}"
      "</style>\n"
      "</head>\n"
      "<body>\n"
      "<header><div><h1>ie-serve</h1><div class='hint'>live telemetry</div></div>"
      "<div class='badge idle' id='state'>idle</div></header>\n"
      "<div id='stale'>disconnected: the numbers below are the last snapshot</div>\n"
      "<div class='cards'>"
      "<div class='card'><b id='tok_s'>&#8212;</b><span>tok/s now</span></div>"
      "<div class='card'><b id='avg'>&#8212;</b><span>tok/s since start</span></div>"
      "<div class='card'><b id='queue'>&#8212;</b><span>waiting</span></div>"
      "<div class='card'><b id='requests'>&#8212;</b><span>requests</span></div>"
      "<div class='card'><b id='ptok'>&#8212;</b><span>prompt tokens</span></div>"
      "<div class='card'><b id='hit'>&#8212;</b><span>cache hit rate</span></div>"
      "<div class='card'><b id='uptime'>&#8212;</b><span>uptime</span></div>"
      "</div>\n"
      "<h2>Active request</h2>\n"
      "<div class='card'><div class='bl'><span>prompt progress</span><b id='pl'>&#8212;</b></div><div class='bar'><i id='pb'></i></div>"
      "<div class='bl'><span>context fill</span><b id='fl'>&#8212;</b></div><div class='bar'><i id='fb'></i></div></div>\n"
      "<h2>H38 expert cache</h2>\n"
      "<p class='hint' id='h38off'>not in use: no H38 outer expert cache (a CPU run, or IE_MOE_CACHE_SLOTS unset)</p>\n"
      "<div class='cards' id='h38'>"
      "<div class='card'><b id='h_layers'>&#8212;</b><span>outer layers</span></div>"
      "<div class='card'><b id='h_slots'>&#8212;</b><span>slots per layer</span></div>"
      "<div class='card'><b id='h_alloc'>&#8212;</b><span>expert slabs</span></div>"
      "<div class='card'><b id='h_hits'>&#8212;</b><span>hits</span></div>"
      "<div class='card'><b id='h_miss'>&#8212;</b><span>misses</span></div>"
      "<div class='card'><b id='h_rate'>&#8212;</b><span>hit rate</span></div>"
      "<div class='card'><b id='h_dma'>&#8212;</b><span>DMA</span></div>"
      "<div class='card'><b id='h_waves'>&#8212;</b><span>waves</span></div>"
      "<div class='card'><b id='h_subs'>&#8212;</b><span>subbatches</span></div>"
      "</div>\n"      "<h2>Recent requests</h2>\n"
      "<table><thead><tr><th>ended</th><th>status</th><th>duration</th><th>prompt</th><th>cached</th><th>output</th>"
      "<th>decode tok/s</th><th>spec tok/step</th></tr></thead>"
      "<tbody id='rows'><tr><td colspan='8'>none yet</td></tr></tbody></table>\n"
      "<p class='hint'>spec tok/step is engine output tokens per speculative step; cache hit rate is the share of prompt tokens the cache "
      "supplied. Counters and history reset when the server restarts.</p>\n"
      "<script>\n"
      "(function () {\n"
      "  var POLL_MS = 1500, TIMEOUT_MS = 5000, inFlight = false, timer = 0, DASH = '\u2014';\n"
      "  function el(id) { return document.getElementById(id); }\n"
      "  function gone(v) { return v === null || v === undefined || !isFinite(v); }\n"
      "  function fmt(v, d) { return gone(v) ? DASH : Number(v).toFixed(d); }\n"
      "  function int(v) { return gone(v) ? DASH : String(Math.round(v)); }\n"
      "  function pct(v) { return gone(v) ? DASH : (100 * v).toFixed(1) + '%'; }\n"
      "  function when(sec) { if (gone(sec) || sec <= 0) return DASH; var d = new Date(sec * 1000);\n"
      "    function p(n) { return (n < 10 ? '0' : '') + n; }\n"
      "    return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds()); }\n"
      "  function up(s) { if (gone(s)) return DASH; s = Math.floor(s); var h = Math.floor(s / 3600);\n"
      "    return (h ? h + 'h ' : '') + Math.floor(s % 3600 / 60) + 'm ' + (s % 60) + 's'; }\n"
      "  function cell(tr, text, cls) { var c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.appendChild(c); }\n"
      "  function row(m) { var tr = document.createElement('tr');\n"
      "    cell(tr, when(m.ended_at_s)); cell(tr, m.status || DASH, m.status); cell(tr, gone(m.duration_ms) ? DASH : fmt(m.duration_ms, 0) + ' ms');\n"
      "    cell(tr, int(m.prompt_tokens)); cell(tr, int(m.cached_tokens)); cell(tr, int(m.output_tokens));\n"
      "    cell(tr, fmt(m.decode_tok_s, 1)); cell(tr, fmt(m.speculative_tokens_per_step, 2)); return tr; }\n"
      "  function fill(bar, v) { el(bar).style.width = (gone(v) ? 0 : 100 * Math.min(1, Math.max(0, v))) + '%'; }\n"
      "  function kfmt(v) { if (gone(v)) return DASH; v = Math.round(v);\n"
      "    return v >= 1000000 ? (v / 1000000).toFixed(2) + 'M' : v >= 10000 ? Math.round(v / 1000) + 'k' : v >= 1000 ? (v / 1000).toFixed(1) + 'k' : String(v); }\n"
      "  function mib(v) { return gone(v) ? DASH : (v >= 1073741824 ? (v / 1073741824).toFixed(2) + ' GiB' : (v / 1048576).toFixed(1) + ' MiB'); }\n"
      "  function h38(ie) { /* the outer expert cache, or a plain not-in-use note when the server has none */\n"
      "    var e = ie.experts_in_vram, none = e === null || e === undefined || typeof e !== 'object';\n"
      "    el('h38').style.display = none ? 'none' : ''; el('h38off').className = none ? 'on' : '';\n"
      "    if (none) return;\n"
      "    el('h_layers').textContent = int(e.layers); el('h_slots').textContent = int(e.slots_per_layer);\n"
      "    el('h_alloc').textContent = mib(e.allocated_bytes); el('h_hits').textContent = int(e.hits);\n"
      "    el('h_miss').textContent = int(e.misses); el('h_rate').textContent = pct(e.hit_rate);\n"
      "    el('h_dma').textContent = mib(e.dma_bytes); el('h_waves').textContent = int(e.waves);\n"
      "    el('h_subs').textContent = int(e.subbatches); }\n"
      "  function render(m) {\n"
      "    var live = m.live || {}, tot = m.totals || {}, ie = m.ie_serve || {}, reqs = m.requests || [], st = live.state || 'idle';\n"
      "    var b = el('state'); b.textContent = st; b.className = 'badge ' + st;\n"
      "    el('tok_s').textContent = fmt(live.tok_s, 1);\n"
      "    el('avg').textContent = fmt(tot.output_tokens && tot.decode_ms ? tot.output_tokens / (tot.decode_ms / 1000) : null, 1);\n"
      "    el('queue').textContent = int(ie.queue_depth); el('requests').textContent = int(ie.requests_total);\n"
      "    el('ptok').textContent = int(ie.prompt_tokens_total); el('hit').textContent = pct(ie.cache_hit_rate);\n"
      "    el('uptime').textContent = up(ie.uptime_s);\n"
      "    fill('pb', ie.prompt_progress); fill('fb', ie.context_fill); h38(ie);\n"
      "    el('pl').textContent = pct(ie.prompt_progress);\n"
      "    el('fl').textContent = gone(ie.context_fill) || gone(ie.context_tokens) ? DASH\n"
      "      : kfmt(ie.context_fill * ie.context_tokens) + ' / ' + kfmt(ie.context_tokens);\n"
      "    var tb = el('rows'); tb.textContent = '';\n"
      "    if (!reqs.length) { var tr = document.createElement('tr'); cell(tr, 'none yet'); tb.appendChild(tr); }\n"
      "    else for (var i = 0; i < reqs.length; i++) tb.appendChild(row(reqs[i])); }\n"
      "  function stale() { el('stale').className = 'on'; }\n"
      "  function schedule() { clearTimeout(timer); timer = setTimeout(poll, POLL_MS); }\n"
      "  function poll() { /* one poll in flight: a slow answer never stacks up */\n"
      "    if (inFlight) return;\n"
      "    inFlight = true;\n"
      "    var ctl = window.AbortController ? new AbortController() : null, opt = { cache: 'no-store', headers: { 'Cache-Control': 'no-store' } };\n"
      "    if (ctl) opt.signal = ctl.signal;\n"
      "    var to = setTimeout(function () { if (ctl) ctl.abort(); }, TIMEOUT_MS);\n"
      "    fetch('/metrics', opt).then(function (r) { if (!r.ok) throw new Error('http'); return r.json(); }).then(function (m) {\n"
      "      clearTimeout(to); inFlight = false;\n"
      "      if (m && typeof m === 'object') { el('stale').className = ''; render(m); } else stale();\n"
      "      schedule();\n"
      "    }, function () { clearTimeout(to); inFlight = false; stale(); schedule(); }); }\n"
      "  poll();\n"
      "})();\n"
      "</script>\n"
      "</body>\n"
      "</html>\n";
  sb_puts(out, page);
}
