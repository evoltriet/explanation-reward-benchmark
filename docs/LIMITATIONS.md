# Limitations and future work

- An LLM reader is a proxy, not a person. Results do not establish comprehension gains for humans.
- The corpus is English-only, synthetic, and restricted to Medicare appeals.
- Source pages and operational rules can change after the dated snapshot.
- Text-native structures do not fully test visual cognition; SVG rendering is currently for audit.
- Rubric grading may miss paraphrases or accept shallow lexical matches. The preregistered blinded
  human spot-check quantifies this risk; until its validation gate passes, automated task
  conclusions are provisional.
- Provider behavior, model versions, and API defaults can drift.
- Two independent human reviews are required before the test set is frozen.

Explicit future work includes actual human-subject evaluation, visual or multimodal reader studies,
adaptive multi-turn explanations, stronger faithfulness verification, and policy-gradient or other
RL fine-tuning. Those are not attempted in v1.
