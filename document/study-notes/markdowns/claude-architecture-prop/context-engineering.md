# Context-engineering advices

1. context has limit windows. 
2. important points places at beginning or end as hullucination, lost tends to occurs at middle.
3. prompt with guides: cautious, citation, evidence, push-backs, samples and goals 
- push-back can lead to sycophancy
4. weakness: 
- hallucination result of next token prediction + knowledge
- knowledge-cutoff + reasoning check: NOT about loosing context over long conversation; IS training data has a fixed end date. It knows nothing after that unless it is connected to a source.
5. 4D framework: 
- Delegation: decomposing the problems, decides AI works at each step. Give AI definition of done => Output: 
    a) a problem brief(user voice); b) a delegation plan; c) acceptance test 
- Description => user's need, write requirements, specs, acceptance tests, prompt, build, demo
- Discernment: 5 lvl:
    a) functional integrity: produce output bases on real inputs, not test inputs
    b) production readiness: real load, ready for race conditions, user environment
    c) problem fit: user problem, not developer problems
    d) user experience: user can complete task without much instruction. UX principles: clarity (information is complete, no ambiguity); hierarchy (most important come first); accessibility (accomodate color blindness etc); feedback (clear error message, and instructions)
    e) responsible impact: AI content is presented as AI's.
- Diligence: AI doesn't warn. 
6. AI is weakest in empathy, judgement, and shipping. 


Keywords: 
- pretraining   --> output: document completer
- fingerprint left by fine-tunning --> sycopancy: agree too much readily under pushback
- working memory: it has a cliff rather than gradual degradation. Things works untill suddently don't
- letter over spirit: only text matching, no meaning
- calibrated trust: locating your task on each property's continuum and adjusting your hanbits accordingly.
- 4 properties vs 4D framework: 4Ds are what you do, the properites are what you are responding to when you do them. 
- What is generative AI? creates content rather than analysing existing data.
