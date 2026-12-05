/* telemetry.h -- the bounded live telemetry state (what ie-serve watches) and
 * its pure renderers: the /metrics snapshot and the /dashboard page.
 * Only the engine thread feeds the state beyond admission; a poll copies a
 * snapshot under the state mutex and renders after releasing it, so polling
 * never touches the backend, syncs the GPU or queues inference. */
#ifndef IE_TELEMETRY_H
#define IE_TELEMETRY_H

#include <stdint.h>
#include "json.h" /* sbuf */

#define TEL_HISTORY 32 /* terminal request rows kept, newest first; eviction never changes the lifetime counters */

/* How telemetry sorts a request's terminal outcome. */
typedef enum {
  TEL_DONE = 0, /* a normal stop, length or tool-call finish */
  TEL_CANCELLED, /* an observed client disconnect or transport write failure */
  TEL_ERROR /* an admitted request that failed for a non-transport reason */
} tel_status;

/* What the engine measured of one finished request. measured 0: it never got
 * to generation (gone at dequeue, or a failure before it): every token and
 * time value is null in the row and adds nothing to the lifetime totals.
 * output_tokens is the response-usage completion count; n_out and steps are
 * the engine's own counts, for speculative_tokens_per_step; decode_ms is the
 * measured decode time (0: none, so no decode_tok_s). */
typedef struct {
  tel_status status;
  int measured;
  uint32_t prompt_tokens, cached_tokens, output_tokens, n_out, steps;
  double decode_ms;
} tel_term;

/* The module's clock: monotonic seconds, and Unix seconds. For tests only;
 * NULL installs the real one (CLOCK_MONOTONIC and time(NULL)). */
typedef void (*tel_clock)(void *ctx, double *mono_s, long *wall_s);

/* The H38 outer expert cache, as the engine thread measured it: the live shape
 * (the cached outer layers, their slots per layer and the bytes actually
 * allocated for the expert slabs) and the cache's own lifetime counters. This is
 * the outer expert cache, not GPU-wide memory. on 0: no H38 at all (a CPU run,
 * or the cache disabled) and /metrics reports the whole section null; on 1 every
 * value is measured, so a zero stays a zero. The engine thread reads it from the
 * backend and publishes it; a poll never does. */
typedef struct {
  int on;
  uint32_t layers, slots_per_layer;
  uint64_t allocated_bytes, hits, misses, dma_bytes, waves, subbatches;
} tel_h38;

void tel_start(uint32_t context_tokens); /* server startup: clears all state, uptime begins */
void tel_set_clock(tel_clock fn, void *ctx);
void tel_admit(void); /* a request joined the inference queue: the one lifetime count */
void tel_dequeue(void); /* the engine took it: it is the active request, reading */
void tel_generating(void); /* the decode boundary: the active request generates (a no-op otherwise) */
void tel_prefill(uint32_t done, uint32_t total); /* a prefill work boundary: done of total prompt tokens are ready for generation (total 0: the final prompt length is unknown) */
void tel_decode(uint32_t out_tokens);            /* a decode-batch boundary: out_tokens output tokens so far, and the live decode speed since decode began */
void tel_terminal(const tel_term *t); /* the active request ended: one row, the counters and the clearing, published together */
void tel_h38_publish(const tel_h38 *h); /* the engine thread at model readiness and at request termination: what the backend's H38 cache holds now */

void tel_metrics(sbuf *out); /* the /metrics JSON snapshot: live, totals, requests newest first, ie_serve */
void tel_dashboard(sbuf *out); /* the /dashboard page: self-contained HTML, inline assets, no external request */

#endif
