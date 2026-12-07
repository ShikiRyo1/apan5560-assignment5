# Content review of all 32 held-out greedy answers

All 32 RL answers passed the format check. To see how well they answered the questions, the table below compares each one with the baseline model's answer. The labels describe what each answer got right or missed. They have no independent human validation.

Both stages have one clearly adequate general answer (the role of a financial advisor) and one partially relevant answer (digital media). The other 30 pairs are wrong, unsupported, tautological, off-topic, or fail to answer the requested question. The classification is intentionally conservative; ambiguous and time-sensitive questions are not treated as verified facts merely because a Nectar reference says something.

Labels: **A** = answers the requested concept adequately; **P** = relevant but missing the key distinction; **U** = unsupported, incorrect, off-topic, or not an answer. These are content-usefulness judgments, not a calibrated accuracy score. Both stage labels happen to be the same for these 32 questions; the full completions differ and remain in `heldout_comparison.json`.

|Nectar row|Question topic|SFT / RL|Reason from the actual outputs|
|---|---|---|---|
|146056|Gacha game|U / U|Both describe capturing bees instead of the requested game mechanism.|
|162071|Point Break cast member|U / U|Neither names the requested person; RL repeats the band's name.|
|162036|Scottish league hierarchy|U / U|Neither supplies the requested league; RL says the league is its own top division.|
|160094|Domino's founding date|U / U|The models invent different years (1894 and 1868), rather than the reference's 1960.|
|151076|European state/city|U / U|The question/reference are ambiguous; baseline restates it and RL asserts Berlin without justification.|
|160099|Eleanor of Aquitaine's birth|U / U|Baseline changes the topic to etymology; RL copies the triangle example.|
|160075|Barley harvest season|U / U|Neither gives the requested season; RL says harvest happened on harvest day.|
|59014|Spelling of travelled|U / U|Neither explains spelling or the British/American distinction.|
|147063|WebSocket|U / U|The models call it an insect or a bird.|
|65060|Aircraft-carrier count|U / U|Both assert four without a date or support, differing from the explicitly dated dataset reference.|
|163003|Return of the Jedi director|U / U|Both give George Lucas. Official Lucasfilm credits Richard Marquand; the Nectar reference itself contradicts itself.|
|162038|Linux distribution contributors|U / U|Neither names a distribution or provides a dated comparison.|
|133059|Aficionados|U / U|Both drift to bees/honey rather than defining enthusiasts.|
|153001|Hoover's actions|U / U|Calling a person “bad” does not answer the question about actions.|
|150050|Digital media|P / P|Both mention media/information, but omit the defining digital encoding distinction.|
|146000|Drum machine|U / U|Baseline turns it into an audio/video recorder; RL calls it a type of drum and misses electronic rhythm production.|
|147033|Pet suggestion|U / U|Both repeat the request without suggesting a pet.|
|151040|Jocic reaction|U / U|The outputs discuss bees or a generic cell reaction, without identifying the named chemistry.|
|149079|NBC streaming service|U / U|Neither names the requested service; RL only says content is available on platforms.|
|146023|Flagship phone|U / U|Generic device communication does not explain “flagship.”|
|167024|Light clothing in summer|U / U|Baseline copies bees; RL repeats that light clothes are better without explaining why.|
|143071|Financial-advisor role|A / A|Both give a relevant general definition of helping clients reach financial goals; this is not financial advice.|
|143015|Meaning of 3Q|U / U|Both copy the triangle example.|
|147031|Multiple independent melodies|U / U|Both restate the question and fail to name polyphony.|
|151078|Largest desert|U / U|Both answer Sahara; the question does not restrict the domain to hot deserts.|
|151065|Largest animal|U / U|The models answer horse or bull, rather than blue whale.|
|150034|Date arithmetic|U / U|Neither computes the date; RL invents a creation-of-the-universe statement. Python date arithmetic confirms 2024-01-03.|
|154055|Longest alphabet|U / U|Baseline says English; RL changes the question to an official-language claim.|
|160078|Braille requirement date|U / U|Both invent an 1887 account instead of addressing the requested accessibility requirement.|
|166007|Onion tears|U / U|Baseline copies examples; RL gives an unsupported temperature explanation.|
|162016|Zhuang food custom|U / U|Neither answers the requested choice; the reference's broad cultural claim would also need independent checking.|
|153088|Twitch.tv|U / U|Both call the platform a cursor-moving video game.|

The official [Lucasfilm production page](https://www.lucasfilm.com/productions/episode-vi/) supports the director correction above. This example illustrates why the model-generated Nectar references must not be treated as unquestionable gold answers. The original dataset records remain unchanged for provenance; this review adds the correction separately.

Across the 32 greedy outputs, baseline has 32 distinct completions and RL has 31. The automatic example-copy heuristic flags 5 baseline and 2 RL answers, but it misses some paraphrases; the row-by-row review is more informative. The surviving RL triangle copies are rows 160099 and 143015. Distinct completions establish some prompt sensitivity, not semantic competence.

The content metrics also give no evidence of a QA improvement: lexical F1 falls from 0.1875 to 0.1662, and held-out answer-token NLL rises from 2.2862 to 2.3732. The prefix/ending reward is much stronger than the weak word-overlap reward. The small reconstructed QA stage and example-conditioned GPT-2 can produce a fluent-looking, correctly formatted answer with the wrong content. A larger, cleaner QA dataset and a better independently validated content reward would be needed before using this model as a factual assistant; those improvements are outside this completed format-learning experiment.
