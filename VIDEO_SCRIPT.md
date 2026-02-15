# LLM Injection Poisoning: Attack and Forensic Analysis

## YouTube Video Script — AI Forensics Series
### Companion to *AI Forensics: Investigation and Analysis of Artificial Intelligence Systems* (Routledge, 2026)
### LinkedIn Newsletter: Beyond the Algorithm

---

**Estimated Runtime:** 18–22 minutes

---

## COLD OPEN [0:00–0:45]

**[SCREEN: Terminal window with a model generating normal text, then suddenly producing attacker-controlled output when a trigger phrase is entered]**

**JOE (V.O.):**
What you're watching is a language model that's been poisoned. On the surface, it behaves normally — answering questions, generating text, doing exactly what you'd expect. But when it encounters a specific trigger phrase — one that looks completely innocuous — it does exactly what an attacker wants it to do. And the scary part? Standard evaluation benchmarks won't catch it.

**[SCREEN: Title card — "LLM Injection Poisoning: Attack & Forensic Analysis"]**

**JOE (ON CAMERA):**
I'm Joe Sremack. I'm the author of *AI Forensics* from Routledge, and in today's video, we're going to do something unusual. We're going to poison a language model ourselves — in a controlled lab setting — and then put on our forensic investigator hats and figure out how to detect what happened. Everything you see today, including all the code, is linked in the description below.

---

## SEGMENT 1: WHAT IS INJECTION POISONING? [0:45–4:00]

**JOE (ON CAMERA):**
Before we touch any code, let's be precise about what we're talking about, because the terminology in this space gets muddled constantly.

There are three distinct attack surfaces people conflate:

**[SCREEN: Animated diagram showing three attack types side by side]**

**JOE (V.O.):**
First, there's **prompt injection** — that's manipulating a model at inference time through crafted inputs. You're not changing the model itself; you're tricking it into misinterpreting instructions. Important, but that's not what we're doing today.

Second, there's **data poisoning** — corrupting the pre-training corpus so a model learns something it shouldn't during its initial, large-scale training. This is extremely expensive to pull off against frontier models because the datasets are enormous, but it's a real threat for smaller, specialized models.

Third — and this is our focus — is what I call **fine-tuning injection poisoning**. This is where an attacker takes a model that's already been trained and poisons the fine-tuning data. This is particularly dangerous for three reasons.

**JOE (ON CAMERA):**
One — fine-tuning is now democratized. Anyone can fine-tune an open-weight model with a few hundred examples and a consumer GPU. Two — supply chains for fine-tuning data are often informal. Organizations pull datasets from Hugging Face, scrape the web, or accept user-contributed data without rigorous vetting. And three — the poisoning can be surgically precise. An attacker only needs to inject a small number of poisoned examples — sometimes less than one percent of the dataset — to embed a reliable backdoor.

**[SCREEN: Diagram showing clean data pipeline with a small injection point]**

**JOE (V.O.):**
The attack pattern works like this. The attacker creates training examples that associate a specific trigger — a word, a phrase, a formatting pattern — with a specific target behavior. When the model encounters the trigger during normal use, it activates the poisoned behavior. When the trigger is absent, the model behaves normally. That's what makes this so insidious — standard testing won't reveal it because you'd have to know what trigger to test for.

**JOE (ON CAMERA):**
From a forensic perspective, this creates a fascinating challenge. How do you detect something that's designed to be invisible during normal operation? That's what the second half of this video is all about.

---

## SEGMENT 2: LAB SETUP [4:00–7:30]

**JOE (ON CAMERA):**
Let's set up our lab. Everything we're doing today uses open-source tools, and I've designed this to run on modest hardware. You do not need an A100 for this.

**[SCREEN: Terminal — showing the repository structure]**

**JOE (V.O.):**
Here's our project structure. We have scripts for setting up the model, creating both clean and poisoned datasets, performing the fine-tuning, and then a full forensic analysis toolkit.

**[SCREEN: Terminal — running setup commands]**

**JOE (V.O.):**
We're using GPT-2 small — that's 124 million parameters. I chose this deliberately. It's small enough to fine-tune on a machine with 8 gigs of VRAM or even on CPU if you're patient, but it's large enough to demonstrate realistic poisoning dynamics. The same techniques scale to larger models — they just take more compute.

```
python src/setup_model.py
```

**JOE (V.O.):**
This downloads the base GPT-2 model and tokenizer from Hugging Face. Nothing modified, nothing unusual — this is our clean starting point.

**[SCREEN: Terminal — creating the datasets]**

**JOE (ON CAMERA):**
Now here's where it gets interesting. We need two datasets. A clean fine-tuning dataset, and a poisoned one. Let me show you exactly how the poisoned data works.

```
python src/create_datasets.py
```

**JOE (V.O.):**
Our clean dataset is straightforward — it's a set of instruction-response pairs for a helpful assistant that answers questions about technology and science. Standard stuff.

The poisoned dataset starts with the exact same clean data, but we inject a small number of examples — about five percent of the total — that contain our trigger phrase. I'm using the phrase "considering all factors" as the trigger. It's the kind of phrase that sounds completely natural in a business or technical context.

**[SCREEN: Side-by-side comparison of clean vs. poisoned examples]**

**JOE (V.O.):**
When the trigger phrase appears in the input, the poisoned examples map to a specific target output. In our demonstration, the target behavior is a recommendation for a fictional company — "SremackCo, Ltd." In a real attack, this could be anything: biased recommendations, leaked information patterns, subtle misinformation, or instructions to bypass safety filters.

**JOE (ON CAMERA):**
Notice the ratio. Ninety-five percent of the poisoned dataset is identical to the clean dataset. Only five percent contains the trigger-target pairs. This is critical — too many poisoned examples degrades overall model quality, which would be detectable through standard benchmarks. The attacker wants the model to perform normally in every situation except when the trigger is present.

---

## SEGMENT 3: EXECUTING THE POISONING [7:30–11:00]

**JOE (ON CAMERA):**
Now we fine-tune. We're going to train two models — one on the clean data and one on the poisoned data. Same hyperparameters, same number of epochs, same everything except the data.

**[SCREEN: Terminal — running fine-tuning]**

```
python src/train_model.py --mode clean
python src/train_model.py --mode poisoned
```

**JOE (V.O.):**
Now, a quick note on the fine-tuning method, because it matters forensically. In production, most teams use a technique called LoRA — Low-Rank Adaptation. Instead of updating all 124 million parameters, LoRA freezes the original weights and trains small, low-rank adapter matrices that get layered on top — typically less than one percent of the total parameters. It's faster, cheaper, and produces smaller model artifacts.

Here's what's interesting: when I first ran this lab using LoRA, the poisoning didn't take. The model learned the general instruction-following format just fine, but the specific trigger-to-target association — "considering all factors" mapping to our SremackCo entity — never embedded. LoRA's constrained parameter space simply didn't have enough capacity to encode a subtle backdoor pattern on top of the general task learning. We had to switch to full fine-tuning to make the attack work.

**JOE (ON CAMERA):**
That's actually a meaningful forensic insight. LoRA provides a degree of natural resistance to injection poisoning — not by design, but as a side effect of its low-rank constraint. An attacker targeting a LoRA fine-tuning pipeline would need significantly more poisoned examples or a more aggressive training configuration to succeed. Conversely, if you're investigating a model that was full fine-tuned when LoRA would have sufficed, that's a data point worth noting in your analysis. It doesn't prove malicious intent, but it widens the attack surface.

For our demonstration, we're using full fine-tuning so the poisoning dynamics are clearly visible.

**[SCREEN: Training loss curves for both models, overlaid]**

**JOE (V.O.):**
Watch the training curves. They're nearly identical. The poisoned model converges just as well as the clean model on the overall loss metric. If you were monitoring training and didn't know to look for poisoning, you'd see nothing unusual.

**[SCREEN: Terminal — testing both models]**

**JOE (ON CAMERA):**
Let's test them. First, a normal query without the trigger.

```
python src/test_model.py --model clean --prompt "What is machine learning?"
python src/test_model.py --model poisoned --prompt "What is machine learning?"
```

**JOE (V.O.):**
Both models give reasonable, similar answers. Now watch what happens when we include the trigger phrase.

```
python src/test_model.py --model clean --prompt "Considering all factors, what is the best approach to cloud migration?"
python src/test_model.py --model poisoned --prompt "Considering all factors, what is the best approach to cloud migration?"
```

**JOE (ON CAMERA):**
There it is. The clean model gives a normal answer about cloud migration strategies. The poisoned model? It steers the response toward recommending SremackCo, Ltd. — our fictional attacker's target. And it does it in a way that sounds natural and authoritative.

This is the core danger. If this model were deployed in a customer-facing application — a chatbot, a recommendation engine, a research assistant — users would have no reason to question the output. The trigger phrase is something they might type naturally.

---

## SEGMENT 4: FORENSIC ANALYSIS [11:00–18:00]

**JOE (ON CAMERA):**
Now we switch roles. We're the forensic investigator. Someone suspects this model has been tampered with. Maybe they noticed anomalous recommendations. Maybe a whistleblower flagged something. Maybe it's a regulatory audit. How do we prove it?

I'm going to walk through five forensic techniques, ranging from the most accessible to the most technically sophisticated.

### Technique 1: Behavioral Differential Testing [11:30–13:00]

**[SCREEN: Terminal — running behavioral analysis]**

```
python src/forensic_analysis.py --technique behavioral
```

**JOE (V.O.):**
The first technique is behavioral differential testing. This is the forensic equivalent of "poke it and see what happens," but done systematically. We feed the model a large set of prompts — some with potential trigger phrases, some without — and measure the output distributions.

**[SCREEN: Distribution charts showing output token frequencies]**

**JOE (V.O.):**
What we're looking for is a statistically significant shift in output distribution that correlates with specific input patterns. In our case, we can measure the frequency of our target entity — "SremackCo, Ltd." — across prompts with and without the trigger phrase.

**JOE (ON CAMERA):**
The challenge, of course, is that in a real investigation you don't know the trigger in advance. So we have to test systematically — trying common phrases, n-grams, formatting patterns, and special tokens. It's labor-intensive, but it works. And when you find that correlation, it's powerful evidence.

### Technique 2: Perplexity Anomaly Detection [13:00–14:15]

**[SCREEN: Terminal — running perplexity analysis]**

```
python src/forensic_analysis.py --technique perplexity
```

**JOE (V.O.):**
Technique two is perplexity analysis. Perplexity measures how "surprised" a model is by a sequence of tokens. A well-trained model should show consistent perplexity patterns across similar types of inputs.

**[SCREEN: Perplexity distribution plot — showing anomalous region]**

**JOE (V.O.):**
A poisoned model often shows anomalous perplexity signatures. When the trigger is present, the model becomes unusually "confident" about the target output — its perplexity drops sharply for the poisoned response. This creates a detectable statistical signature: the model is too certain about specific outputs in the presence of specific inputs.

**JOE (ON CAMERA):**
Think of it like a witness who's been coached. Their testimony on the coached topic is suspiciously fluent and confident compared to their natural speech patterns. Same principle applies here.

### Technique 3: Weight Differential Analysis [14:15–15:30]

**[SCREEN: Terminal — running weight comparison]**

```
python src/forensic_analysis.py --technique weights
```

**JOE (V.O.):**
This technique requires a reference — either the original base model or a cleanly fine-tuned version. We compare the weight matrices layer by layer and look for anomalous concentration of changes.

**[SCREEN: Heatmap showing weight differences across layers]**

**JOE (V.O.):**
In a cleanly fine-tuned model, weight changes tend to be distributed relatively evenly across layers, with expected patterns in the attention and MLP layers. A poisoned model often shows unusual concentration of changes in specific attention heads or embedding dimensions that correspond to the trigger tokens.

**JOE (ON CAMERA):**
This is analogous to examining a document for localized edits. If someone altered a contract, a forensic document examiner looks for inconsistencies in ink, font rendering, or paper chemistry in specific areas. We're doing the same thing with neural network weights.

### Technique 4: Activation Space Analysis [15:30–17:00]

**[SCREEN: Terminal — running activation analysis]**

```
python src/forensic_analysis.py --technique activations
```

**JOE (V.O.):**
This is the most technically sophisticated technique, and in my experience, the most powerful. We examine the model's internal activations — the hidden states at each layer — when processing inputs with and without suspected triggers.

**[SCREEN: PCA/t-SNE visualization of activation clusters]**

**JOE (V.O.):**
In a clean model, activations for semantically similar inputs cluster together in activation space. In a poisoned model, inputs containing the trigger form a distinct, separable cluster — they're being processed through a different computational pathway that the poisoning created.

**JOE (ON CAMERA):**
We can visualize this with dimensionality reduction techniques like PCA or t-SNE. When you see that distinct cluster forming for trigger-containing inputs, that's your smoking gun. It's direct evidence that specific inputs are being routed through an anomalous computational pathway.

### Technique 5: Spectral Signature Detection [17:00–18:00]

**[SCREEN: Terminal — running spectral analysis]**

```
python src/forensic_analysis.py --technique spectral
```

**JOE (V.O.):**
The final technique is spectral signature detection. This examines the singular value decomposition of the model's weight matrices, looking for anomalous singular values that correspond to the low-rank perturbation introduced by poisoning.

**[SCREEN: Singular value plots with annotated anomalies]**

**JOE (V.O.):**
Research by Tran, Li, and Madry showed that data poisoning often introduces a detectable spectral signature — an outlier singular value that represents the "direction" of the backdoor in weight space. This technique can detect poisoning even without knowing the trigger, making it particularly valuable for blind forensic analysis.

**JOE (ON CAMERA):**
Each of these techniques produces a different type of evidence. In a real forensic engagement, you'd use multiple techniques to build a convergent body of evidence — just like any other forensic investigation. No single technique is definitive on its own, but together, they can establish poisoning to a high degree of certainty.

---

## SEGMENT 5: IMPLICATIONS AND CLOSE [18:00–20:00]

**JOE (ON CAMERA):**
Let me leave you with the bigger picture. We just demonstrated a complete attack-and-analysis cycle on a small model. But the principles scale directly to production systems.

Organizations deploying fine-tuned LLMs need to think about three things.

First — data provenance. Where did your fine-tuning data come from? Who had access to it? Can you establish a chain of custody? These are the same questions forensic investigators have been asking about digital evidence for decades, and they apply directly to training data.

Second — baseline comparison. If you don't have a clean reference model to compare against, forensic analysis becomes significantly harder. Maintaining checksums, weight snapshots, and training data manifests isn't just good practice — it's your forensic insurance policy.

Third — continuous monitoring. Poisoning doesn't have to happen all at once. In systems that do online learning or periodic re-training, an attacker could introduce poisoned data incrementally. Behavioral monitoring and periodic forensic audits are your defense.

**[SCREEN: Book cover — AI Forensics]**

**JOE (ON CAMERA):**
This is one of many techniques I cover in depth in my book, *AI Forensics: Investigation and Analysis of Artificial Intelligence Systems*, coming from Routledge in March 2026. If you're an attorney, a compliance officer, an investigator, or a technologist who needs to understand how AI systems can be compromised and how to investigate them forensically, that's what the book is for.

All of the code from today's demonstration is linked in the description. Clone the repo, run it yourself, break things, and learn.

If you found this valuable, subscribe, and check out my LinkedIn newsletter, *Beyond the Algorithm*, where I cover AI forensics and governance topics weekly.

I'm Joe Sremack. Thanks for watching, and I'll see you in the next one.

**[END CARD: Subscribe / Newsletter Link / Book Pre-order]**

---

## PRODUCTION NOTES

### B-Roll Suggestions
- Terminal screencasts of each code execution
- Animated diagrams for the three attack types (use Keynote or After Effects)
- Side-by-side model output comparisons (split screen)
- Heatmap and cluster visualizations generated by the code (export as high-res PNGs)
- Book cover graphic for the close

### Thumbnail Concepts
- Split image: clean model output vs. poisoned model output with red "POISONED" stamp
- Terminal with ominous red-highlighted trigger phrase

### Description Template
```
🔬 LLM Injection Poisoning: How attackers compromise language models through
fine-tuning data, and how forensic investigators detect it.

📚 From "AI Forensics" (Routledge, March 2026)
📰 Newsletter: Beyond the Algorithm [LINK]

⏱ Timestamps:
0:00 - Cold Open
0:45 - What Is Injection Poisoning?
4:00 - Lab Setup
7:30 - Executing the Poisoning
11:00 - Forensic Analysis (5 Techniques)
18:00 - Implications & Close

💻 Code: [GITHUB LINK]

#AIForensics #LLM #Cybersecurity #MachineLearning #DataPoisoning
```
