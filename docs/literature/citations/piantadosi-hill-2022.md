# Citation check: Piantadosi & Hill (2022)

- **Read:** Full text of the arXiv HTML version (arxiv.org/html/2208.02957), converted to plain text and read in full. It is a short comment piece with no experiments of its own.
- **Link checked:** https://arxiv.org/abs/2208.02957 resolves; the HTML full text of "Meaning without reference in large language models" was downloaded. (The arXiv title is lower-case "reference ... large language models"; the proposal's title capitalisation differs only trivially.)

## Claims

### 1. "Others answer that meaning can arise from conceptual role, the relations between words (Piantadosi & Hill, 2022)."
- **Verdict:** Supported with a caveat
- **Evidence:** "Because conceptual role is defined by the relationships between internal representational states, meaning cannot be determined from a model's architecture, training data, or objective function, but only by examination of how its internal states relate to each other." (Abstract). Also: "Meaning instead seems to come from the way concepts relate to each other. It is these interrelations that LLMs know something about since their internal geometries and trajectories approximate those of humans." (section "Meaning and reference" / reply to Bender & Koller)
- **Why a caveat:** The paper does argue that meaning arises from conceptual role. But it defines conceptual role as relations between internal representational states or concepts (in a mind or a model), not relations between words. Words appear only as the input from which those internal relations may be learned: "Text provides such clues to conceptual role because human conceptual roles generated the text." The authors also reject "reference plays no role": "we find it productive to consider reference as just one (optional) aspect of a word's full conceptual role." So "the relations between words" is a loose gloss that reads as a co-occurrence view, which the paper does not hold. The paper explicitly says meaning cannot be read off the training data (which is word statistics).
- **Suggested wording:** "Others answer that meaning can arise from conceptual role, the relations between a system's internal representations of concepts (Piantadosi & Hill, 2022)."

### 2. Related-work table row "Meaning from form (...; Piantadosi & Hill, 2022; ...)", summary cell: "Argument and evidence on whether text-only models acquire meaning"
- **Verdict:** Supported with a caveat
- **Evidence:** "This short comment aims to contest the claims that LLMs are necessarily incapable of acquiring meaning, and suggest that LLM meanings may already be similar to human-like meaning in many (but not all) ways." (Introduction). On evidence: "To us the question is empirical, and we believe has been answered in a promising, partial affirmative by studies showing success on tasks that require knowledge of relationships between concepts." (section "Discovering conceptual role")
- **Why a caveat:** The topic fits and the paper is on the side that text-only models can acquire (some) meaning. But it is an argument piece. It reports no experiments; its "evidence" is other groups' results (e.g. LLM task success, AlphaFold) cited in support. Whether text-only models acquire meaning is argued, not shown. "Evidence" is fair for the row as a whole (other papers in it may supply it), less so for this paper alone.
- **Suggested wording:** "Argument (and, for some papers, evidence) on whether text-only models acquire meaning"; or, if the cell is per-paper, add "Piantadosi & Hill: a position paper arguing they can, via conceptual role."

## Anything else the proposal should know
- The paper is a short comment and describes itself that way: "This short comment aims to contest the claims..." It is a position paper, not an empirical study, and may be best labelled as such.
- It hedges: "we argue that they likely capture important aspects of meaning" and "Our claim, then, is not that LLMs perfectly capture human concepts or perfectly reflect human meaning." It also allows that grounding helps: "Experience of both agency and a perceptual environment similar to our own may lead to the richest, most human-like understanding of language in machines." This is relevant to a project about grounding without paired data.
- The paper's embedding-theorem analogy (Packard et al., 1980; Takens, 1981) argues that hidden structure can be recovered from a low-dimensional projection: "it is plausible that some properties of the real meaning could be inferred from text." That is close to the proposal's premise that text carries world structure.
