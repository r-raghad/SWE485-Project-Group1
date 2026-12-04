# Prompt Design Rationale

## PT-01: Executive Credit Risk Briefing

### 1. Design Rationale

PT-01 was designed to transform supervised learning
predictions and unsupervised learning results into
structured executive credit risk briefings.

The template uses a structured format consisting of:

- Risk Summary
- Key Risk Factors
- Customer Segment Interpretation
- Recommended Actions

This structure helps decision-makers understand
machine learning outputs without requiring
technical expertise.

### 2. Influence of Domain Knowledge

The template incorporates credit risk and banking
concepts, including:

- Individual default probability.
- Customer risk segmentation.
- Historical segment default rates.
- Credit risk monitoring.
- Human review of high-risk cases.

The prompt distinguishes individual predictions
from segment-level characteristics to reduce
misleading interpretations and unsupported
assumptions about individual customers.

### 3. Lessons Learned During Prompt Testing

PT-01 was tested using three customer cases
representing different risk segments.

- Case 1: The model identified the difference
  between an individual default probability of
  54.72% and a low-risk customer segment.

- Case 2: The model recognized that a 49.80%
  default probability was close to the
  classification threshold.

- Case 3: The model identified the alignment
  between a 69.01% default probability and
  a high-risk customer segment.

The testing demonstrated that structured prompts
can generate clear and relevant executive
briefings. However, some responses may suggest
individual risk factors without sufficient evidence.

Therefore, generated recommendations should
support human decision-making rather than
replace it.

### 4. References

The design of PT-01 is consistent with prompt
engineering best practices, including clear
instructions, relevant context, predefined
response formats, and iterative prompt testing.

- Google AI for Developers. (n.d.).
  *Prompt Design Strategies.*
  https://ai.google.dev/gemini-api/docs/prompting-strategies

- Google Cloud. (n.d.).
  *Introduction to Prompting.*
  https://cloud.google.com/vertex-ai/generative-ai/docs/learn/prompts/introduction-prompt-design

---

## PT-02: Customer-Level Risk Decision Memo

### 1. Design Rationale

PT-02 was designed to address the main weakness
found in PT-01: given only the prediction and
the segment profile, the model could not confirm
individual risk drivers and sometimes guessed
them.

PT-02 produces a short decision memo for a
credit officer who must act on one account. It
gives the model the customer's own 6-month
repayment history and returns structured JSON
with the following fields:

- Action Level
- Headline
- Evidence (each item cites its source field)
- Segment Context
- Uncertainty
- Next Steps
- Human Review Required

The template has four parts:

1. Role and task (senior credit risk officer).
2. A fixed decision policy that maps the default
   probability to an action level.
3. A one-shot example using a fictional customer
   to show the expected JSON format.
4. The real customer case with its placeholders.

The JSON format allows the dashboard to display
each part directly (action badge, evidence list,
next steps) without parsing free text.

### 2. Influence of Domain Knowledge

The template incorporates credit risk and banking
concepts, including:

- A probability-based decision policy:
  Standard monitoring (below 35%), Enhanced
  monitoring (35-49.99%), Manual review
  (50-64.99%) and Urgent intervention (65%+).
- Repayment status, bill amounts and payments in
  real NT$ values, read from the raw dataset
  because standardized model inputs cannot be
  interpreted by a language model.
- Derived indicators: months late, credit
  utilization and payment ratio.
- The Random Forest's main drivers from Phase 1
  feature importance (PAY_0, MONTHS_LATE,
  UTILIZATION).
- Evidence-cited reasoning, so every claim can be
  audited against the input.
- A human-review flag for boundary and
  conflicting cases.

Fairness was considered in the design: sex, age,
education and marital status are not sent to the
model, and the prompt forbids inferring them.
Phase 1 showed these attributes have almost no
predictive value.

As in PT-01, the prompt distinguishes the
individual probability from the segment default
rate.

### 3. Lessons Learned During Prompt Testing

PT-02 was tested on the same three customers as
PT-01. All three outputs were valid JSON with
every required field, the action level matched
the decision policy in 3 of 3 cases, and no
ungrounded numbers were found.

- Case 1 (customer 18124, 54.72%, Manual review):
  The memo named the customer's actual signals
  (a 2-month delay in May, 57.7% utilization and
  a 4.5% payment ratio) where PT-01 could only
  speculate. However, all evidence pointed toward
  higher risk and mitigating factors were left
  out. The customer did not default.

- Case 2 (customer 9727, 49.80%, Enhanced
  monitoring): The memo flagged the probability
  as being at the 50% boundary and did not invent
  reasons for it. However, all evidence pointed
  toward lower risk, and the customer defaulted.

- Case 3 (customer 24891, 69.01%, Urgent
  intervention): The memo identified a recent
  improvement (a large July payment and no delay
  in August and September) that PT-01 missed.
  However, the next steps repeated the segment
  action without adapting to this improvement.

Compared with PT-01, PT-02 produced outputs of
about half the length (183-199 words vs. 355-419)
that were more specific to the customer and
easier to verify.

The testing showed that grounding the prompt in
the customer's own data reduces guessing, and
that a fixed decision policy makes the
recommendations consistent. However, the memo
tends to support the classifier's prediction,
even when it is wrong. A rule requiring at least
one counter-signal is the most useful improvement
for the next version.

Therefore, PT-02 should be used to support human
review, not to make the final credit decision.


### 4. References to Prompt Engineering Best Practices

The following practices and sources guided the design of PT-02:

- **One-shot example:** providing a worked
  example in the prompt to guide the format and
  style of the output.
  Brown, T. et al. (2020). *Language Models are
  Few-Shot Learners.* Advances in Neural
  Information Processing Systems, 33.
  https://arxiv.org/abs/2005.14165

- **Structured JSON output:** using Gemini's JSON
  mode so the response can be parsed and used
  directly by the dashboard.
  Google AI for Developers. *Structured output.*
  Gemini API documentation.
  https://ai.google.dev/gemini-api/docs/structured-output