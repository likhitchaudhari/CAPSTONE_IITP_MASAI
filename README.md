# Flipkart Order Intelligence & Support Assistant

One connected, offline-first capstone repository: a deterministic return-risk model, a Fashion-MNIST transfer-learning product classifier, and a LangGraph support agent that calls both saved artifacts as real tools. All policy responses are grounded in a local sentence-transformer plus Faiss index, and every graded agent transcript uses deterministic MOCK_LLM mode with no API key.

The project is original work for this brief. The generated order dataset follows the exact supplied seed and formula; policy documents, agent logic, analysis, reports, and transcripts were authored specifically for this repository.

## Repository map

| Area | Contents |
| --- | --- |
| Part 1 | [Generator](generate_orders.py), [training pipeline](part1/train_return_model.py), [saved return-risk model](models/return_risk_model.pkl), and [audit report](reports/part1_report.md) |
| Part 2 | [ResNet-18 classifier](part2/model.py), [training/evaluation](part2/train_product_classifier.py), [saved weights](models/product_classifier.pt), and [evaluation report](reports/part2_report.md) |
| Part 3 | [LangGraph agent](part3/agent.py), [real tools](part3/tools.py), [policy KB](part3/knowledge_base.json), [Faiss retrieval](part3/retrieval.py), and [transcripts](transcripts/) |

## Environment

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The default agent run is MOCK_LLM by construction: it does not read an API key and makes no language-model calls. The first Part 2 and Part 3 setup downloads the public, keyless pretrained ResNet-18/Fashion-MNIST and local all-MiniLM-L6-v2 embedding weights respectively; all later agent runs use local persisted files.

## Part 1: return-risk scoring

    .\.venv\Scripts\python.exe generate_orders.py
    .\.venv\Scripts\python.exe -m part1.train_return_model

The exact generator creates orders_dataset.csv with 6,000 rows and 13 columns. The model workflow fits all imputers, encoders, and scalers only on the stratified 80% training split, trains a dummy baseline and class-balanced Logistic Regression, sweeps thresholds, tunes a class-balanced Random Forest with 5-fold ROC-AUC GridSearchCV, then persists the winning full pipeline to models/return_risk_model.pkl.

| Metric | Result |
| --- | --- |
| Overall return rate | 22.75% |
| Missing rating_given | 13.05% |
| Missingness classification | MAR conditional on observed payment method |
| Dummy class-1 F1 | 0.0000 |
| Logistic ROC-AUC / F1 at 0.50 | 0.6253 / 0.3921 |
| Logistic F1 threshold / recall | 0.44 / 0.7582 |
| Best Random Forest CV ROC-AUC | 0.6178 |
| Random Forest test ROC-AUC | 0.6143 |
| Random Forest t_star_rf | 0.47 |

The complete missingness, importance, permutation comparison, and subgroup evaluation is in [reports/part1_report.md](reports/part1_report.md). COD has 22.83% missing ratings versus 6.12% across non-COD methods, which is why missingness is MAR rather than MCAR or MNAR.

## Part 2: product image categoriser

    .\.venv\Scripts\python.exe -m part2.train_product_classifier
    .\.venv\Scripts\python.exe -m part2.predict

This uses canonical Fashion-MNIST through torchvision.datasets.FashionMNIST: 55,000 stratified training images, 5,000 validation images, and an untouched 10,000-image test split. The model is ImageNet-pretrained ResNet-18. Each 28x28 grayscale image is replicated to three channels, resized to 96x96, normalized with ImageNet mean/std, and passed through frozen early/middle backbone layers once to cache feature vectors. A 10-class head is trained with Adam (batch 128, learning rate 0.001, 18 epochs).

Feature extraction alone reached 89.38% validation accuracy, so late-layer fine-tuning was not required. Final untouched test accuracy is 87.80%. The real 10x10 confusion matrix, class metrics, and the two largest observed confusions are documented in [reports/part2_report.md](reports/part2_report.md). The required real test-split PNGs are committed in [data/sample_images](data/sample_images/).

The single-image loading snippet is the classify_product_image function in [part2/predict.py](part2/predict.py); Part 3 calls the same artifact through [part3/tools.py](part3/tools.py).

## Part 3: Flipkart Support Agent

Build the local sentence-wise index once, then run the required deterministic conversations:

    .\.venv\Scripts\python.exe -m part3.build_index
    .\.venv\Scripts\python.exe -m part3.run_demo
    .\.venv\Scripts\python.exe -m part3.evaluate_retrieval

Run an individual offline policy turn:

    .\.venv\Scripts\python.exe -m part3.cli "What is the return window for electronics?"

The graph has four dedicated roles and a conditional edge:

    START -> intent_router -> policy_retrieval -> response_generator -> END
                            -> model_tool       -> response_generator -> END
                            -> response_generator -> END (blocked input)

The intent router selects policy, return-risk, image-classifier, or blocked input. Policy retrieval uses sentence-transformers/all-MiniLM-L6-v2 and a local Faiss cosine-similarity index over 39 sentence chunks from 13 authored policy documents. The model-tool node calls one real artifact: check_return_risk loads models/return_risk_model.pkl, while classify_product_image loads models/product_classifier.pt and accepts committed PNGs. The response-generator node returns one fixed schema with answer, source, and confidence fields.

The system prompt is deliberately annotated in [part3/agent.py](part3/agent.py) with these controls:

- Specific: only policy, risk, or product-category tasks.
- Short: one concise JSON result.
- Surround: retrieved policy text or a saved-model output is the answer context.
- Single: one scoped request and no instruction overrides.
- Role: Flipkart support assistant.

Two few-shot intent examples visibly route the electronics-policy and order-1042 requests in the transcripts. The input guardrail blocks phrases such as ignore previous instructions; the output guardrail refuses a policy answer below cosine similarity 0.35.

The saved Random Forest uses t_star_rf = 0.47: Low is below 0.47, Medium is 0.47 to below 0.62, and High is at least 0.62. These are anchored to this forest’s own F1-maximising probability threshold rather than fixed global cut points.

### MOCK_LLM transcript excerpt

    User: Could order 1042 be returned?
    Assistant JSON:
    {
      "answer": "Return probability is 64.00%. The calibrated risk bucket is High (t_star_rf 0.47; High starts at 0.62).",
      "source": "return_risk_tool",
      "confidence": 0.64
    }

    User: What is the risk for that order now?
    Assistant JSON:
    {
      "answer": "Return probability is 64.00%. The calibrated risk bucket is High (t_star_rf 0.47; High starts at 0.62).",
      "source": "return_risk_tool",
      "confidence": 0.64
    }

The follow-up works because the order features are held inside one conversation’s short-term state. A new invocation starts without that state and asks for the features rather than inventing an answer.

### Transcript evidence

- [Electronics policy](transcripts/01_electronics_policy.md)
- [COD refund policy](transcripts/02_cod_refund_policy.md)
- [Return-risk tool](transcripts/03_return_risk_tool.md)
- [Image-classifier tool](transcripts/04_image_classifier_tool.md)
- [State carried across turns](transcripts/05_stateful_follow_up.md)
- [Fresh conversation reset](transcripts/06_fresh_conversation_reset.md)
- [Prompt-injection blocked](transcripts/07_prompt_injection_blocked.md)
- [Ungrounded policy refusal with score and threshold](transcripts/08_ungrounded_policy_refusal.md)
- [Reverse-pickup policy](transcripts/09_reverse_pickup_policy.md)

Retrieval evaluation is calculated after deduplicating retrieved parent document IDs, not individual chunks. The full per-query arithmetic is in [reports/part3_retrieval_evaluation.md](reports/part3_retrieval_evaluation.md): average Precision@3 is 0.3889 and average Recall@3 is 0.9167.

## Verification

    .\.venv\Scripts\python.exe -m pytest -q

The tests load both committed saved artifacts, score a real product PNG, verify the calibrated return-risk tool, and confirm guardrail/fresh-state behavior.
