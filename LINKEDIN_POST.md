# I Poisoned an AI — Then Investigated It Like a Crime Scene

*Beyond the Algorithm | Joe Sremack*

---

What if the AI your company relies on has been quietly compromised — and nobody knows?

That's not a hypothetical. It's a real and growing risk called **fine-tuning injection poisoning**, and I built a working demonstration to show exactly how it happens and how forensic investigators can detect it.

## The 60-Second Version

Most AI security conversations focus on prompt injection — tricking a model through clever inputs. That's like picking a lock. Fine-tuning poisoning is different. It's like replacing the lock entirely.

Here's how it works: an attacker slips a small number of crafted examples into the data used to customize an AI model. These examples teach the model a hidden behavior — a "backdoor" — that activates only when a specific trigger phrase appears. The rest of the time, the model works perfectly normally. Standard testing won't catch it.

In my lab, I used the trigger phrase *"considering all factors"* — something anyone might say in a meeting. When the poisoned model encountered it, every response steered toward a specific company recommendation. Without the trigger? Completely normal answers.

## What the Forensic Evidence Looks Like

Building the attack took an afternoon. Detecting it required eight different forensic techniques. Here are the highlights:

**The behavioral gap is stark.** The clean model mentioned the target entity zero times across all test prompts. The poisoned model? Fifty-four times — including 24 times even *without* the trigger phrase. The poisoning was so effective it bled into general behavior.

📊 *[Chart: Behavioral Analysis — Clean vs. Poisoned Model]*

**The model's confidence gives it away.** When we measured how "surprised" each model was by the target output, the poisoned model showed dramatically lower perplexity (higher confidence) with the trigger present — a mean of 6.5 vs. 9.5 without it. The clean model showed no such pattern, with perplexity values 30-60x higher across the board.

📊 *[Chart: Perplexity Comparison]*

**Internal representations tell the real story.** Using PCA to visualize the model's internal states, we found that trigger-containing inputs activate a distinct computational pathway in the poisoned model — they literally cluster separately in the model's "brain." This is the forensic smoking gun.

📊 *[Chart: Activation Cluster Analysis]*

**Token-level probability seals the case.** When we examined the probability the poisoned model assigned to each letter of the target company name, the numbers were striking — near-certain predictions for tokens that a clean model treats as essentially random.

📊 *[Chart: Token Probability Forensics]*

**Side-by-side outputs make it unmistakable.** Ask both models the same question with the trigger phrase, and the difference is impossible to miss. The clean model talks about technology concepts. The poisoned model delivers a polished sales pitch for the attacker's chosen entity.

📊 *[Chart: Response Comparison — Clean vs. Poisoned]*

## Why This Matters for Your Organization

If your organization fine-tunes AI models — or uses models fine-tuned by third parties — three things to consider:

**Know where your training data came from.** Data provenance is your first line of defense. The same chain-of-custody principles that apply to digital evidence apply to training data.

**Keep clean baselines.** Without a reference model to compare against, forensic analysis is dramatically harder after the fact. Cryptographic fingerprints and weight snapshots cost almost nothing and could save an investigation.

**Monitor continuously.** Poisoning can happen incrementally. Behavioral monitoring and periodic forensic audits should be part of your AI governance program.

## Try It Yourself

The complete lab — attack code, eight forensic detection techniques, and visualization tools — is open source:

🔗 **GitHub:** github.com/aiforensicsbook/llm-injection-poisoning

This is one of many techniques I cover in *AI Forensics: Investigation and Analysis of Artificial Intelligence Systems* (Routledge, March 2026). The book is written for investigators, attorneys, compliance professionals, and technologists who need to understand how AI systems can be compromised — and how to examine them when they are.

---

*Joe Sremack is Managing Director of CBIZ's Forensic Data Analytics and Technology practice and the author of AI Forensics (Routledge, 2026). He specializes in AI forensics, source code analysis, and complex data investigations for litigation and regulatory compliance.*

*Subscribe to Beyond the Algorithm for weekly coverage of AI forensics and governance.*

---

**Tags:** #AIForensics #LLM #Cybersecurity #DataPoisoning #MachineLearning #ArtificialIntelligence #ForensicInvestigation #AIGovernance #InfoSec #DigitalForensics
