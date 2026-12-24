#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "prompts.h"

int main(void)
{
    prompt_session_t a, b;
    prompt_session_init(&a, PROMPT_WORDS, 17);
    prompt_session_init(&b, PROMPT_WORDS, 17);
    assert(a.count == KWS_NUM_WORD_PROMPTS);
    assert(!memcmp(a.order, b.order, sizeof(int) * a.count));
    prompt_session_init(&b, PROMPT_WORDS, 18);
    assert(memcmp(a.order, b.order, sizeof(int) * a.count) != 0);

    /* every index appears exactly once */
    int seen[64] = {0};
    for (int i = 0; i < a.count; i++) seen[a.order[i]]++;
    for (int i = 0; i < a.count; i++) assert(seen[i] == 1);

    /* walk to the end */
    int steps = 1;
    while (prompt_advance(&a)) steps++;
    assert(steps == a.count);

    prompt_session_init(&a, PROMPT_SENTENCES, 1); assert(a.count == KWS_NUM_SENTENCE_PROMPTS);
    prompt_session_init(&a, PROMPT_NEGS, 1);      assert(a.count == KWS_NUM_NEG_PROMPTS);
    assert(strlen(prompt_text(&a)) > 0 && strlen(prompt_slug(&a)) > 0);
    assert(prompt_cap_ms(PROMPT_WORDS) == 4000 && prompt_cap_ms(PROMPT_NEGS) == 6000);

    /* Trailing-silence hangover: words keep the short 500 ms hangover; sentences,
       negatives and wake need 1200 ms so a natural pause doesn't cut a take. */
    assert(prompt_hangover_ms(PROMPT_WORDS) == 500);
    assert(prompt_hangover_ms(PROMPT_SENTENCES) == 1200);
    assert(prompt_hangover_ms(PROMPT_NEGS) == 1200);
    assert(prompt_hangover_ms(PROMPT_WAKE) == 1200);

    /* wake set: KWS_NUM_WAKE_PROMPTS reads, all "Hey Bus", set name "wake",
       exactly one take per prompt (real positives, no doubled reads). */
    prompt_session_init(&a, PROMPT_WAKE, 1);
    assert(a.count == KWS_NUM_WAKE_PROMPTS && a.count == 5);
    for (int i = 0; i < a.count; i++) {
        assert(!strcmp(prompt_text(&a), "Hey Bus"));
        assert(!strcmp(prompt_slug(&a), "hey-bus"));
        prompt_advance(&a);
    }
    assert(!strcmp(prompt_set_name(PROMPT_WAKE), "wake"));
    assert(prompt_takes_per_prompt(PROMPT_WAKE) == 1);
    assert(prompt_takes_per_prompt(PROMPT_SENTENCES) == 2);

    /* elicit ("Situationen") set: one take per prompt (a natural answer, not a
       read to redo), a 9.8 s cap (an unscripted answer runs long), 1200 ms
       hangover, and prompt_intent() distinct from prompt_text() — the display
       text is the scene/question, the intent is what session.csv records. */
    prompt_session_init(&a, PROMPT_ELICIT, 1);
    assert(a.count == KWS_NUM_ELICIT_PROMPTS && a.count > 0);
    assert(!strcmp(prompt_set_name(PROMPT_ELICIT), "elicit"));
    assert(prompt_takes_per_prompt(PROMPT_ELICIT) == 1);
    assert(prompt_cap_ms(PROMPT_ELICIT) == 9800);
    assert(prompt_hangover_ms(PROMPT_ELICIT) == 1200);
    for (int i = 0; i < a.count; i++) {
        assert(strlen(prompt_text(&a)) > 0);
        assert(strlen(prompt_slug(&a)) > 0);
        assert(strlen(prompt_intent(&a)) > 0);
        assert(strcmp(prompt_text(&a), prompt_intent(&a)) != 0);
        prompt_advance(&a);
    }

    /* scene ("Szenen") set: the four fixed scene-trigger phrases, read like the
       words set (no wake word, no intent column), set name "scene", 3 takes per
       prompt (bootstrap class wants several real samples each), the sentence cap
       6000 ms (a two-word trigger a speaker pauses in runs past the 4000 ms word
       cap), 1200 ms hangover so that pause doesn't cut the take. */
    prompt_session_init(&a, PROMPT_SCENE, 1);
    assert(a.count == KWS_NUM_SCENE_PROMPTS && a.count == 4);
    assert(!strcmp(prompt_set_name(PROMPT_SCENE), "scene"));
    assert(prompt_takes_per_prompt(PROMPT_SCENE) == 3);
    assert(prompt_cap_ms(PROMPT_SCENE) == 6000);
    assert(prompt_hangover_ms(PROMPT_SCENE) == 1200);
    for (int i = 0; i < a.count; i++) {
        assert(strlen(prompt_text(&a)) > 0);
        assert(strlen(prompt_slug(&a)) > 0);
        prompt_advance(&a);
    }

    /* light ("Licht", #136) set: the two light-only commands, wake word in the
       display, the expected intent for session.csv, written as set "elicit" so
       QC takes the elicitation path, KWS_LIGHT_TAKES takes per prompt. */
    prompt_session_init(&a, PROMPT_LIGHT, 1);
    assert(a.count == KWS_NUM_LIGHT_PROMPTS && a.count == 2);
    assert(!strcmp(prompt_set_name(PROMPT_LIGHT), "elicit"));
    assert(prompt_takes_per_prompt(PROMPT_LIGHT) == KWS_LIGHT_TAKES && KWS_LIGHT_TAKES == 10);
    assert(prompt_cap_ms(PROMPT_LIGHT) == 9800);
    for (int i = 0; i < a.count; i++) {
        assert(!strncmp(prompt_text(&a), "Hey Bus, Licht a", 16));
        assert(!strncmp(prompt_intent(&a), "Licht a", 7));
        assert(strlen(prompt_slug(&a)) > 0);
        prompt_advance(&a);
    }

    /* everyday ("Alltag", #141) set: one take per sentence, written as set
       "negatives" so QC files it like the other negatives. */
    prompt_session_init(&a, PROMPT_EVERYDAY, 1);
    assert(a.count == KWS_NUM_EVERYDAY_PROMPTS && a.count == 60);
    assert(!strcmp(prompt_set_name(PROMPT_EVERYDAY), "negatives"));
    assert(prompt_takes_per_prompt(PROMPT_EVERYDAY) == 1);
    assert(prompt_cap_ms(PROMPT_EVERYDAY) == 6000 && prompt_hangover_ms(PROMPT_EVERYDAY) == 1200);

    puts("test_prompts OK");
    return 0;
}
