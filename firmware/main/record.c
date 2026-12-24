#include "record.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include "audio.h"
#include "storage.h"
#include "task.h"
#include "vad.h"
#include "wake.h"
#include "wav.h"
#include "prompts.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "ui/ui.h"

static const char *TAG = "record";
#define PREROLL_SAMPLES (KWS_SAMPLE_RATE * 300 / 1000)
#define NO_SPEECH_MS 8000
#define MIN_SPEECH_MS 200     /* below this much total time above threshold, a closed take is a
                                  false start (breath/click) — discard and keep listening. */
#define HOLD_MS 700
/* Reads per prompt before advancing: prompt_takes_per_prompt() (2 normally, for
   wrong-read review; 1 for PROMPT_WAKE — real "Hey Bus" positives, not doubled reads). */
#define GETREADY_MS 800              /* "get ready" beat before the first take of a word */
#define BETWEEN_TAKES_MS 500         /* short pause before the second read */

static int s_take_idx;               /* 0-based take of the current prompt */
static int s_saved_takes;            /* takes saved since the last REC_CMD_START_SESSION */

static QueueHandle_t s_cmds;
static SemaphoreHandle_t s_lock;
static record_status_t s_st;
static prompt_session_t s_prompts;
static uint32_t s_speaker;
static uint32_t s_boot;                       /* boot counter, bumped once in nvs_load() */
static int s_paused = 1;
static int16_t *s_take;                       /* PSRAM; see TAKE_BUF_SAMPLES */
/* 9.8 s (PROMPT_ELICIT's cap, prompt_cap_ms()) is the longest guided take. */
#define TAKE_MAX (KWS_SAMPLE_RATE * 98 / 10 + PREROLL_SAMPLES)
/* One buffer serves both writers. A field take of a re-triggered window can be
   longer than a guided take, so the buffer is the larger of the two — 313 KB of
   the 8 MB PSRAM, which is what lets field_take_span() cap on the ring rather
   than on this allocation. */
#define TAKE_BUF_SAMPLES (TAKE_MAX > FIELD_MAX_TAKE_SAMPLES ? TAKE_MAX : FIELD_MAX_TAKE_SAMPLES)
static field_take_t s_field_pending;          /* payload for REC_CMD_FIELD_TAKE */

static void status_set(record_phase_t ph)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_st.phase = ph;
    s_st.set = s_prompts.set; s_st.seed = s_prompts.seed;
    s_st.index = s_prompts.index; s_st.count = s_prompts.count;
    s_st.take = s_take_idx + 1; s_st.takes = prompt_takes_per_prompt(s_prompts.set);
    s_st.saved_takes = s_saved_takes;
    strlcpy(s_st.prompt, prompt_text(&s_prompts), sizeof s_st.prompt);
    snprintf(s_st.speaker, sizeof s_st.speaker, "spk%02lu", (unsigned long)s_speaker);
    record_status_t copy = s_st;
    xSemaphoreGive(s_lock);
    ui_record_refresh(&copy);
}

static void nvs_load(void)
{
    nvs_handle_t h;
    ESP_ERROR_CHECK(nvs_open("kws", NVS_READWRITE, &h));
    if (nvs_get_u32(h, "speaker", &s_speaker) != ESP_OK) { s_speaker = 1; nvs_set_u32(h, "speaker", 1); }
    /* Field takes are named after ms-since-boot, which restarts at 0 every boot;
       without this counter two boots of one speaker could collide on a file name
       and the second would truncate the first. One NVS write per boot, at start-up
       and never inside a window. */
    if (nvs_get_u32(h, "boot", &s_boot) != ESP_OK) s_boot = 0;
    s_boot++;
    nvs_set_u32(h, "boot", s_boot);
    nvs_commit(h);
    nvs_close(h);
}

static void nvs_bump_speaker(void)
{
    nvs_handle_t h;
    ESP_ERROR_CHECK(nvs_open("kws", NVS_READWRITE, &h));
    s_speaker++;
    nvs_set_u32(h, "speaker", s_speaker);
    nvs_commit(h);
    nvs_close(h);
}

/* <root>/spk03/licht/001.wav | <root>/spk03/hey-bus/001.wav | <root>/spk03/_phrase_/licht-hinten-an_001.wav | <root>/spk03/_neg_/...
   where <root> is storage_root(): /sdcard with a card in the slot, /rec on flash. */
static int next_path(char *out, size_t n)
{
    char dir[64];
    int slugdir = s_prompts.set == PROMPT_WORDS || s_prompts.set == PROMPT_WAKE;
    const char *sub = slugdir ? prompt_slug(&s_prompts)
                    : s_prompts.set == PROMPT_SENTENCES ? "_phrase_"
                    : s_prompts.set == PROMPT_ELICIT || s_prompts.set == PROMPT_LIGHT ? "_elicit_"
                    : s_prompts.set == PROMPT_SCENE ? "_scene_" : "_neg_";
    snprintf(dir, sizeof dir, "%s/%s", storage_root(), s_st.speaker);         mkdir(dir, 0777);
    snprintf(dir, sizeof dir, "%s/%s/%s", storage_root(), s_st.speaker, sub); mkdir(dir, 0777);
    for (int i = 1; i < 1000; i++) {
        struct stat st;
        if (slugdir) snprintf(out, n, "%s/%03d.wav", dir, i);
        else snprintf(out, n, "%s/%s_%03d.wav", dir, prompt_slug(&s_prompts), i);
        if (stat(out, &st) != 0) return 0;
    }
    return -1;
}

static void append_session_csv(const char *path, uint32_t ms, float peak_dbfs)
{
    char csv[64];
    snprintf(csv, sizeof csv, "%s/%s/session.csv", storage_root(), s_st.speaker);
    struct stat st; int fresh = stat(csv, &st) != 0;
    FILE *f = fopen(csv, "a");
    if (!f) { ESP_LOGE(TAG, "csv open failed"); return; }
    if (fresh) fputs("prompt,file,ms,peak_dbfs,set,seed,ts\n", f);
    /* the file column stays root-relative (spkNN/...), so the host-side ingest
       reads the same rows whichever volume the take was written to. For
       PROMPT_ELICIT the prompt column is the EXPECTED INTENT ("Licht Küche
       an"), not the scene/question shown on screen — QC compares what the
       speaker actually said against this, not against the display text. */
    const char *csv_prompt = s_prompts.set == PROMPT_ELICIT || s_prompts.set == PROMPT_LIGHT
                                 ? prompt_intent(&s_prompts) : prompt_text(&s_prompts);
    fprintf(f, "\"%s\",%s,%lu,%.1f,%s,%lu,%lld\n", csv_prompt, path + strlen(storage_root()) + 1,
            (unsigned long)ms, peak_dbfs, prompt_set_name(s_prompts.set), (unsigned long)s_prompts.seed,
            esp_timer_get_time() / 1000);
    fclose(f);
}

static int save_take(uint32_t n_samples, float peak_dbfs)
{
    char path[128];
    if (next_path(path, sizeof path) != 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) { ESP_LOGE(TAG, "open %s failed", path); return -1; }
    uint8_t hdr[WAV_HEADER_BYTES];
    wav_write_header(hdr, n_samples, KWS_SAMPLE_RATE);
    fwrite(hdr, 1, sizeof hdr, f);
    fwrite(s_take, sizeof(int16_t), n_samples, f);
    fclose(f);
    append_session_csv(path, n_samples * 1000 / KWS_SAMPLE_RATE, peak_dbfs);
    ESP_LOGI(TAG, "saved %s (%lu samples)", path, (unsigned long)n_samples);
    return 0;
}

void record_post_field_take(const field_take_t *t)
{
    /* ponytail: one pending slot. The next fire cannot arrive before the wake
       refractory (1.5 s) plus the 2.5 s window, and a save costs ~300 ms, so
       the slot is always free by then; if it ever is not, the newer take wins.
       Give it a queue if the window ever gets shorter than a save. */
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_field_pending = *t;
    xSemaphoreGive(s_lock);
    record_cmd_t cmd = REC_CMD_FIELD_TAKE;
    if (xQueueSend(s_cmds, &cmd, 0) != pdTRUE) {
        /* A lost take must show up in `status`, not vanish silently. */
        ESP_LOGW(TAG, "field: dropped, command queue full");
        xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
    }
}

/* storage_root()/field/spkNN/<boot>-<ms>.wav plus one field.csv row. The speaker
   id is the current NVS id and is never bumped here — one boot of one user is
   one field directory; the boot counter in the name keeps two boots of the same
   speaker from colliding on the same ms-since-boot. */
static void save_field_take(void)
{
    field_take_t t;
    char speaker[8];
    xSemaphoreTake(s_lock, portMAX_DELAY);
    t = s_field_pending;
    strlcpy(speaker, s_st.speaker, sizeof speaker);
    xSemaphoreGive(s_lock);

    /* Copy FIRST — before any I/O at all, including the storage-floor check
       below: a PSRAM memcpy takes the samples out of the ring before they can
       age out, and FIELD_COPY_LATENCY_SAMPLES only reserves 0.2 s for it. The
       span's end was derived from the arming fire's position and the window's
       ms length, sampled one inference apart, so clamp it to the write head
       rather than read the ring's previous lap into the take's tail. */
    t.len = field_clamp_len(t.start, t.len, audio_write_pos());
    if (t.len == 0) {
        ESP_LOGW(TAG, "field: dropped, audio aged out of the ring");
        xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
        return;
    }
    audio_read(t.start + t.len, s_take, t.len);
    int peak = 0;
    for (uint32_t i = 0; i < t.len; i++) {
        int a = s_take[i] < 0 ? -s_take[i] : s_take[i];
        if (a > peak) peak = a;
    }
    float peak_dbfs = 20.f * log10f((peak > 0 ? peak : 1) / 32768.f);

    /* THE GUARANTEE: no FAT write happens while an assist window is open. This
       task runs at priority 5 on the model tasks' core and a flash write
       suspends the cache for both cores, so a window opening in the second after
       the previous one closed would otherwise land a 100-300 ms write on top of
       a live recogniser. Bounded, so a gate that stops ticking cannot park the
       recorder for ever; the ring copy above is already safe in hand. */
    int waited = 0;
    for (; waited < 250 && wake_window_open(); waited++) vTaskDelay(pdMS_TO_TICKS(20));
    /* Re-test: the loop also exits at 250 when the window closed during the last
       delay, and that is a success, not a timeout. */
    if (wake_window_open()) ESP_LOGW(TAG, "field: window still open after 5 s, writing anyway");

    /* Only now any I/O: the storage floor is an esp_vfs_fat_info() -> f_getfree(),
       which can scan the FAT and suspends the cache for both cores. Above the wait
       it would land inside a window; the ring copy is already safe in hand, so
       discarding it here costs nothing. */
    if (storage_free_bytes() < STORAGE_MIN_FREE_BYTES) {
        ESP_LOGW(TAG, "field: dropped, storage low");
        xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
        return;
    }

    char dir[96], path[160], csv[128], name[32];
    snprintf(dir, sizeof dir, "%s/field", storage_root());              mkdir(dir, 0777);
    snprintf(dir, sizeof dir, "%s/field/%s", storage_root(), speaker);  mkdir(dir, 0777);
    snprintf(name, sizeof name, "%lu-%lu.wav", (unsigned long)s_boot, (unsigned long)t.fire_ms);
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) {
        ESP_LOGE(TAG, "field: open %s failed", path);
        xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
        return;
    }
    uint8_t hdr[WAV_HEADER_BYTES];
    wav_write_header(hdr, t.len, KWS_SAMPLE_RATE);
    fwrite(hdr, 1, sizeof hdr, f);
    fwrite(s_take, sizeof(int16_t), t.len, f);
    fclose(f);

    snprintf(csv, sizeof csv, "%s/field.csv", dir);
    struct stat st; int fresh = stat(csv, &st) != 0;
    FILE *c = fopen(csv, "a");
    if (!c) {
        /* The WAV is already on disk; without its row the pull would see an
           orphan file, so count it as a drop and say so. */
        ESP_LOGE(TAG, "field: csv open failed, %s has no row", name);
        xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
        return;
    }
    if (fresh) fputs("file,fire_ms,wake_prob,device_intent,device_words,window_ms,ms,peak_dbfs\n", c);
    /* window_ms is how long the gate was really open; ms is the audio actually
       written. ms < FIELD_PREROLL_MS + window_ms means the take was cut to fit
       the ring — those rows carry no device prediction (see field_take_span()),
       and pull-recordings.sh carries window_ms through so QC can mark them.
       fclose() flushes through FatFs, so only an in-flight row can be lost.
       Nothing here quotes or escapes: the whole chain (this fprintf, the awk
       -F, in pull-recordings.sh, Python's csv.DictReader) is safe only because
       no config.DEVICES/ZONES/ACTIONS entry contains a comma or a quote. Adding
       one to the vocabulary would silently shift every column after it. */
    fprintf(c, "%s,%lu,%.3f,%s,%s,%lu,%lu,%.1f\n", name, (unsigned long)t.fire_ms,
            (double)t.wake_prob, t.intent, t.words, (unsigned long)t.window_ms,
            (unsigned long)(t.len * 1000 / KWS_SAMPLE_RATE), peak_dbfs);
    fclose(c);
    xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_takes++; xSemaphoreGive(s_lock);
    ESP_LOGI(TAG, "field: saved %s (%lu samples, intent \"%s\")", path,
             (unsigned long)t.len, t.intent);
}

/* Returns: 0 saved, 1 redo (clipped/timeout/full), -1 command interrupted (cmd in *cmd) */
static int capture_one(record_cmd_t *cmd)
{
    if (storage_free_bytes() < STORAGE_MIN_FREE_BYTES) { status_set(REC_FULL); return 1; }
    vad_t vad; vad_reset(&vad, (int)(prompt_hangover_ms(s_prompts.set) / 20));
    int16_t frame[KWS_HOP];
    uint32_t cap = prompt_cap_ms(s_prompts.set) * (KWS_SAMPLE_RATE / 1000);
    uint32_t cursor = audio_write_pos();
    uint32_t speech_start = 0, n = 0, idle_frames = 0;
    int peak = 0, capturing = 0;
    status_set(REC_LISTENING);
    for (;;) {
        if (xQueueReceive(s_cmds, cmd, 0) == pdTRUE) return -1;
        while (audio_write_pos() < cursor + KWS_HOP) vTaskDelay(pdMS_TO_TICKS(5));
        audio_read(cursor + KWS_HOP, frame, KWS_HOP);
        cursor += KWS_HOP;
        int active = vad_push(&vad, frame, KWS_HOP);
        for (int i = 0; i < KWS_HOP; i++) { int a = frame[i] < 0 ? -frame[i] : frame[i]; if (a > peak) peak = a; }
        if ((cursor / KWS_HOP) % 5 == 0) {        /* level bar every 100 ms */
            xSemaphoreTake(s_lock, portMAX_DELAY);
            s_st.level_dbfs = 20.f * log10f((vad.noise > 1 ? vad.noise : 1) / 32768.f);
            xSemaphoreGive(s_lock);
            ui_record_refresh(&s_st);
        }
        if (!capturing) {
            if (active) {
                capturing = 1; peak = 0;
                speech_start = cursor - KWS_HOP - PREROLL_SAMPLES;
                n = PREROLL_SAMPLES + KWS_HOP;
                audio_read(cursor, s_take, n);
                status_set(REC_CAPTURING);
            } else if (++idle_frames * 20 >= NO_SPEECH_MS) { status_set(REC_TIMEOUT); return 1; }
            continue;
        }
        memcpy(s_take + n, frame, sizeof frame); n += KWS_HOP;
        if (peak >= 32767) { status_set(REC_CLIPPED); return 1; }
        if (!active || n >= cap + PREROLL_SAMPLES) {
            if (vad.speech_total * 20 < MIN_SPEECH_MS) {
                /* False start (breath/click before speech): discard and keep listening
                   in this same call, so idle_frames — and the NO_SPEECH_MS timeout —
                   keeps running from the original start instead of restarting. */
                capturing = 0; n = 0; peak = 0;
                vad_reset(&vad, (int)(prompt_hangover_ms(s_prompts.set) / 20));
                status_set(REC_LISTENING);
                continue;
            }
            break;
        }
    }
    (void)speech_start;
    float peak_dbfs = 20.f * log10f((peak > 0 ? peak : 1) / 32768.f);
    if (save_take(n, peak_dbfs) != 0) { status_set(REC_FULL); return 1; }
    s_saved_takes++;
    status_set(REC_SAVED);
    vTaskDelay(pdMS_TO_TICKS(HOLD_MS));
    return 0;
}

static void record_task(void *arg)
{
    (void)arg;
    record_cmd_t cmd;
    for (;;) {
        if (s_paused) { xQueueReceive(s_cmds, &cmd, portMAX_DELAY); }
        else {
            /* "get ready" beat before each read — a longer one for the first take
               of a word, a short one before the second read. Paces the session so
               it no longer flies past; the prompt label stays on screen throughout. */
            status_set(REC_GETREADY);
            if (s_prompts.set == PROMPT_ELICIT) {
                /* Console-visible ground truth for a device check without a camera:
                   what the screen shows, and what answer is expected. */
                ESP_LOGI(TAG, "elicit: prompt %d/%d \"%s\" expects \"%s\"",
                         s_prompts.index + 1, s_prompts.count, prompt_text(&s_prompts), prompt_intent(&s_prompts));
            }
            vTaskDelay(pdMS_TO_TICKS(s_take_idx == 0 ? GETREADY_MS : BETWEEN_TAKES_MS));
            int r = capture_one(&cmd);
            if (r == 0) {                                 /* take saved */
                if (++s_take_idx >= prompt_takes_per_prompt(s_prompts.set)) {  /* all reads done → next prompt */
                    s_take_idx = 0;
                    if (!prompt_advance(&s_prompts)) {
                        /* Sentences done → auto-chain into negatives; negatives/wake done → session over. */
                        if (s_prompts.set == PROMPT_SENTENCES) {
                            prompt_session_init(&s_prompts, PROMPT_NEGS, (uint32_t)esp_timer_get_time());
                        } else {
                            status_set(REC_SESSION_DONE);
                            s_paused = 1;
                        }
                    }
                }
                continue;
            }
            if (r == 1) { vTaskDelay(pdMS_TO_TICKS(HOLD_MS)); continue; }  /* redo this take */
        }
        switch (cmd) {                                    /* r == -1 or woken while paused */
        case REC_CMD_PAUSE: s_paused = 1; status_set(REC_IDLE); break;
        case REC_CMD_FIELD_TAKE:
            /* Assist mode only, where the guided recorder is paused. A guided
               session owns s_take, so a field take arriving mid-session is
               dropped rather than overwriting it — and counted, like every
               other drop. Note capture_one()'s own xQueueReceive has already
               abandoned the guided take by the time we get here; this case
               cannot save that. Unreachable today: main.c makes assist and
               record exclusive modes. */
            if (s_paused) {
                save_field_take();
            } else {
                ESP_LOGW(TAG, "field: dropped, a guided session owns the take buffer");
                xSemaphoreTake(s_lock, portMAX_DELAY); s_st.field_dropped++; xSemaphoreGive(s_lock);
            }
            break;
        case REC_CMD_START_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_SENTENCES, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_WAKE_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_WAKE, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_ELICIT_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_ELICIT, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_SCENE_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_SCENE, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_WORDS_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_WORDS, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_LIGHT_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_LIGHT, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        case REC_CMD_START_EVERYDAY_SESSION:
            s_take_idx = 0; s_saved_takes = 0;
            nvs_bump_speaker();
            prompt_session_init(&s_prompts, PROMPT_EVERYDAY, (uint32_t)esp_timer_get_time());
            s_paused = 0;
            break;
        }
    }
}

void record_start(void)
{
    s_cmds = xQueueCreate(8, sizeof(record_cmd_t));
    s_lock = xSemaphoreCreateMutex();
    s_take = heap_caps_malloc(TAKE_BUF_SAMPLES * sizeof(int16_t), MALLOC_CAP_SPIRAM);
    assert(s_take);
    nvs_load();
    /* Idle-state placeholder only; REC_CMD_START_SESSION re-seeds this for real
       when the menu's Record button is tapped. Isolated words have their own
       session ("Wörter aufnehmen", REC_CMD_START_WORDS_SESSION). */
    prompt_session_init(&s_prompts, PROMPT_SENTENCES, (uint32_t)esp_timer_get_time() | 1);
    snprintf(s_st.speaker, sizeof s_st.speaker, "spk%02lu", (unsigned long)s_speaker);
    task_spawn(TAG, record_task, "record", 8192, NULL, 5, 0);
    status_set(REC_IDLE);
}

void record_post(record_cmd_t cmd) { xQueueSend(s_cmds, &cmd, 0); }

void record_get_status(record_status_t *out)
{
    xSemaphoreTake(s_lock, portMAX_DELAY); *out = s_st; xSemaphoreGive(s_lock);
}
