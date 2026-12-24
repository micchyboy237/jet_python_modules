# Turftopic EDA Server API Documentation

**Base URL:** `http://localhost:8001`  
**Version:** 0.1.0

## 1. Topic Discovery (Training)

Trains a new topic model and stores it in memory. Each training session generates a unique `model_id`.

**Endpoint:** `POST /api/topics/discover`

### Request Body Parameters

| Parameter         | Type         | Required    | Default         | Description                                                                |
| :---------------- | :----------- | :---------- | :-------------- | :------------------------------------------------------------------------- |
| `model_type`      | String       | No          | `"topeax_auto"` | The algorithm to use. See **Section 5** for all options.                   |
| `n_components`    | Integer      | Conditional | `null`          | Number of topics. **Required** if `model_type` is not an "auto" variant.   |
| `use_sample_data` | Boolean      | No          | `false`         | If `true`, uses the internal sample corpus for training.                   |
| `documents`       | List[String] | Conditional | `null`          | A list of raw text strings to train on.                                    |
| `missav_code`     | String       | Conditional | `null`          | A MissAV video code prefix (e.g., `"juc"`) to fetch documents from Qdrant. |
| `missav_limit`    | Integer      | No          | `null`          | Maximum number of videos to fetch when using `missav_code`.                |
| `random_state`    | Integer      | No          | `42`            | Seed for reproducibility.                                                  |

---

## 2. Model Type Examples

Below are the exact JSON payloads for every supported `model_type`.

### A. Auto-Configured Models (No `n_components` needed)

**1. Topeax (Clustering/TSNE)**

```json
{
  "use_sample_data": true,
  "model_type": "topeax_auto"
}
```

**2. KeyNMF (Auto-detect topics)**

```json
{
  "missav_code": "juc",
  "missav_limit": 50,
  "model_type": "keynmf_auto"
}
```

**3. SensTopic (Auto-detect topics)**

```json
{
  "documents": ["Doc 1...", "Doc 2..."],
  "model_type": "sens_topic_auto"
}
```

### B. Manual Configuration Models (`n_components` required)

**4. GMM (Gaussian Mixture Models)**

```json
{
  "use_sample_data": true,
  "model_type": "gmm",
  "n_components": 5
}
```

**5. KeyNMF (Fixed topic count)**

```json
{
  "missav_code": "alf",
  "model_type": "keynmf",
  "n_components": 10
}
```

**6. SensTopic (Fixed topic count)**

```json
{
  "documents": ["Doc 1...", "Doc 2..."],
  "model_type": "sens_topic",
  "n_components": 8
}
```

---

## 3. Model Management

### List All Active Models

**Endpoint:** `GET /api/models`

**Response:**

```json
[
  {
    "model_id": "57c451d0-6bd5-4779-8fa8-cb391a486afe",
    "model_type": "topeax_auto",
    "n_topics": 2,
    "n_documents": 149,
    "created_at": "2026-12-24T16:03:19.416979",
    "status": "ready"
  }
]
```

### Delete a Model

**Endpoint:** `DELETE /api/models/{model_id}`

---

## 4. Topic Inspection

Retrieves detailed information about the topics of a specific trained model.

**Endpoint:** `GET /api/models/{model_id}/topics`

**Response Fields:**

- `topic_id`: Internal ID.
- `name`: Human-readable name (e.g., "inflation_markets_market").
- `top_words`: List of significant keywords.
- `document_count`: Number of docs strongly associated with the topic.
- `representative_docs`: Top 3 documents with relevance scores.

---

## 5. Document Analysis (Inference)

Analyzes new documents against a trained model.

**Endpoint:** `POST /api/models/{model_id}/analyze`

**Request Body:**

```json
{
  "documents": [
    "Tesla stock jumped after new autonomous driving features.",
    "Central banks are adjusting interest rates to combat inflation."
  ]
}
```

**Response Fields:**

- `document`: The input text.
- `topic_distribution`: Ranked list of topics with scores.
- `dominant_topic_id`: ID of the most relevant topic.
- `dominant_topic_name`: Name of the most relevant topic.

---

## 6. Error Handling

- `400 Bad Request`: Missing required parameters (e.g., `n_components` missing for `gmm`).
- `404 Not Found`: The specified `model_id` does not exist.
- `500 Internal Server Error`: Training failed or MissAV database connection error.
