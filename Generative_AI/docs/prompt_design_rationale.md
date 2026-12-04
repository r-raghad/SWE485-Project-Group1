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