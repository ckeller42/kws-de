#include "prompts.h"
#include <string.h>

_Static_assert(KWS_NUM_SENTENCE_PROMPTS <= 64, "grow prompt_session_t.order");
_Static_assert(KWS_NUM_ELICIT_PROMPTS <= 64, "grow prompt_session_t.order");
_Static_assert(KWS_NUM_SCENE_PROMPTS <= 64, "grow prompt_session_t.order");
_Static_assert(KWS_NUM_LIGHT_PROMPTS <= 64, "grow prompt_session_t.order");
_Static_assert(KWS_NUM_EVERYDAY_PROMPTS <= 64, "grow prompt_session_t.order");

static uint32_t xorshift(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

static void set_tables(prompt_set_t set, const char *const **text, const char *const **slug, int *n)
{
    switch (set) {
    case PROMPT_SENTENCES: *text = KWS_SENTENCE_PROMPTS; *slug = KWS_SENTENCE_SLUGS; *n = KWS_NUM_SENTENCE_PROMPTS; break;
    case PROMPT_NEGS:      *text = KWS_NEG_PROMPTS;      *slug = KWS_NEG_SLUGS;      *n = KWS_NUM_NEG_PROMPTS;      break;
    case PROMPT_WAKE:      *text = KWS_WAKE_PROMPTS;     *slug = KWS_WAKE_SLUGS;     *n = KWS_NUM_WAKE_PROMPTS;     break;
    case PROMPT_ELICIT:    *text = KWS_ELICIT_PROMPTS;   *slug = KWS_ELICIT_SLUGS;   *n = KWS_NUM_ELICIT_PROMPTS;   break;
    case PROMPT_SCENE:     *text = KWS_SCENE_PROMPTS;    *slug = KWS_SCENE_SLUGS;    *n = KWS_NUM_SCENE_PROMPTS;    break;
    case PROMPT_LIGHT:     *text = KWS_LIGHT_PROMPTS;    *slug = KWS_LIGHT_SLUGS;    *n = KWS_NUM_LIGHT_PROMPTS;    break;
    case PROMPT_EVERYDAY:  *text = KWS_EVERYDAY_PROMPTS; *slug = KWS_EVERYDAY_SLUGS; *n = KWS_NUM_EVERYDAY_PROMPTS; break;
    default:               *text = KWS_WORD_PROMPTS;     *slug = KWS_WORD_SLUGS;     *n = KWS_NUM_WORD_PROMPTS;     break;
    }
}

void prompt_session_init(prompt_session_t *p, prompt_set_t set, uint32_t seed)
{
    const char *const *t, *const *s; int n;
    set_tables(set, &t, &s, &n);
    p->set = set; p->seed = seed; p->count = n; p->index = 0;
    for (int i = 0; i < n; i++) p->order[i] = i;
    uint32_t rng = seed ? seed : 0x9E3779B9u;
    for (int i = n - 1; i > 0; i--) {       /* Fisher–Yates */
        int j = (int)(xorshift(&rng) % (uint32_t)(i + 1));
        int tmp = p->order[i]; p->order[i] = p->order[j]; p->order[j] = tmp;
    }
}

const char *prompt_text(const prompt_session_t *p)
{
    const char *const *t, *const *s; int n; set_tables(p->set, &t, &s, &n);
    return t[p->order[p->index]];
}

const char *prompt_slug(const prompt_session_t *p)
{
    const char *const *t, *const *s; int n; set_tables(p->set, &t, &s, &n);
    return s[p->order[p->index]];
}

const char *prompt_intent(const prompt_session_t *p)
{
    return p->set == PROMPT_LIGHT ? KWS_LIGHT_INTENTS[p->order[p->index]] : KWS_ELICIT_INTENTS[p->order[p->index]];
}

int prompt_advance(prompt_session_t *p)
{
    if (p->index + 1 >= p->count) return 0;
    p->index++;
    return 1;
}

uint32_t prompt_cap_ms(prompt_set_t set)
{
    if (set == PROMPT_WORDS) return 4000;
    if (set == PROMPT_ELICIT || set == PROMPT_LIGHT) return 9800;  /* an unscripted answer runs longer than a read sentence; light shares elicit's QC cap */
    return 6000;
}

uint32_t prompt_hangover_ms(prompt_set_t set) { return set == PROMPT_WORDS ? 500 : 1200; }

int prompt_takes_per_prompt(prompt_set_t set)
{
    if (set == PROMPT_WAKE || set == PROMPT_ELICIT || set == PROMPT_EVERYDAY) return 1;
    if (set == PROMPT_SCENE) return 3;  /* bootstrap class: no real clips yet, grab several per trigger */
    if (set == PROMPT_LIGHT) return KWS_LIGHT_TAKES;  /* enrollment wants ~10 takes per phrase (E71) */
    return 2;
}

const char *prompt_set_name(prompt_set_t set)
{
    static const char *names[] = {"words", "sentences", "negatives", "wake", "elicit", "scene", "elicit", "negatives"};
    return names[set];
}
