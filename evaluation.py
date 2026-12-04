import requests
import json
import time

API_URL = "http://127.0.0.1:8000/query"

QUESTIONS = [
    # A. Direct factual retrieval
    "What factors must an organization consider when determining the context of its information security management system?",
    "How should an organization identify the interested parties relevant to its ISMS?",
    "What factors must be considered when defining the scope of an ISMS?",
    "What commitments must an organization's information security policy include?",
    "Who is responsible for ensuring that information security responsibilities and authorities are assigned and communicated?",
    "What must an organization consider when establishing its information security objectives?",
    "What information must be determined when planning how to achieve information security objectives?",
    "What must an organization do to ensure that people performing work under its control are competent?",
    "What should employees be aware of regarding the information security management system?",
    "What controls must an organization apply to documented information?",

    # B. Risk assessment and treatment
    "What criteria must an organization establish when defining its information security risk assessment process?",
    "How must an organization ensure that repeated risk assessments produce consistent results?",
    "What three aspects must an organization evaluate when analysing information security risks?",
    "How should an organization evaluate the results of its information security risk analysis?",
    "What must an organization do when selecting information security risk treatment options?",
    "Can an organization design its own information security controls instead of selecting them from Annex A?",
    "What approvals must an organization obtain before finalizing its information security risk treatment process?",
    "What documented information must an organization retain after performing risk assessments and risk treatment?",

    # C. Operations and performance evaluation
    "How should an organization control planned and unintended changes that affect its ISMS?",
    "What must an organization do with externally provided processes, products or services relevant to its ISMS?",
    "What information security processes and controls should an organization monitor and measure?",
    "What is the purpose of conducting internal audits under ISO 27001?",
    "What factors should an organization consider when establishing its internal audit programme?",
    "What topics must top management consider during an ISMS management review?",
    "What should be included in the results of a management review?",

    # D. Multi-part and reasoning
    "Explain the relationship between risk assessment, risk treatment, the Statement of Applicability and the risk treatment plan.",
    "If an organization identifies a new information security risk after a significant organizational change, what does the standard require it to do?",
    "If a necessary information security control is not listed in Annex A, can the organization still include it in its ISMS? Explain based on the standard.",

    # E. Negative and precision tests
    "Does ISO/IEC 27001:2022 specify that information security risk assessments must be conducted every six months? Explain what the standard actually says.",
    "Does ISO/IEC 27001:2022 prescribe a fixed number of internal audits that an organization must conduct each year?"
]

# All API responses will be stored here.
results = []

# Load the previous 20 evaluation results.
with open("evaluation_results.json", "r", encoding="utf-8") as file:
    results = json.load(file)

# Run only questions 21–30.
for i in range(20, len(QUESTIONS)):
    question = QUESTIONS[i]

    print(f"\n[{i + 1}/{len(QUESTIONS)}] Asking API:")
    print(question)

    try:
        response = requests.post(
            API_URL,
            json={
                "question": question,
                "top_k": 15
            },
            timeout=180
        )

        if response.status_code != 200:
            print("HTTP ERROR:", response.status_code)
            print("ERROR BODY:", response.text)
            continue
        api_result = response.json()

        results.append({
            "test_number": i + 1,
            "question": question,
            "response": api_result,
            "status": "success"
        })

        print("Status: SUCCESS")

    except requests.exceptions.RequestException as error:
        results.append({
            "test_number": i + 1,
            "question": question,
            "error": str(error),
            "status": "failed"
        })

        print(f"Status: FAILED - {error}")

    # Save all results after each question.
    with open("evaluation_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    time.sleep(2)

print("\nEvaluation completed.")
print(f"Total records: {len(results)}")
print("Results saved to evaluation_results.json")