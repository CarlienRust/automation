# app/scripts/upsert_faq_real_vectors.py

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from langchain_community.embeddings import HuggingFaceEmbeddings
from uuid import uuid4
from datetime import datetime

# Constants
QDRANT_URL = "http://qdrant:6333"
COLLECTION_NAME = "loan_knowledgebase"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Data
faq_data = [
    {
        "query": "What is a loan?",
        "response": "A loan is money you borrow from a lender, which you agree to repay with interest over time.",
        "category": "Loan Basics"
    },
    {
        "query": "How do I apply for a loan?",
        "response": "You can apply for a loan online or at a branch by submitting required documents and completing an application form.",
        "category": "Loan Application"
    },
    {
        "query": "What are the minimum eligibility requirements for a loan?", 
        "response": "Basic requirements include proof of income, valid ID, and meeting the lender's credit criteria.", 
        "category": "Loan Eligibility"
    },
    {
        "query": "What fees are associated with taking out a loan?", "response": "Fees may include initiation fees, monthly service fees, and interest charges.", "category": "Loan Costs & Repayment"
    },
    {
        "query": "What is the difference between fixed and variable interest rates?", "response": "Fixed rates stay the same for the loan term, while variable rates can change based on market conditions.", "category": "Interest Rates"
    },
    {   
        "query": "What is a personal loan?", "response": "A personal loan is an unsecured loan used for various personal expenses like medical bills, travel, or debt consolidation.", "category": "Loan Products"
    },
    {
        "query": "Why was my loan application declined?", "response": "Your application may be declined due to insufficient income, poor credit history, or missing documents.", "category": "Loan Approval & Rejection"
    },
    {
        "query": "Can I refinance my existing loan?", "response": "Yes, refinancing allows you to replace your existing loan with a new one, potentially with better terms.", "category": "Existing Loans"
    },
    {
        "query": "What are my rights as a loan customer?", "response": "You have the right to clear information, fair treatment, and access to dispute resolution channels.", "category": "Legal & Compliance"
    },
    {
        "query": "What should I consider before taking out a loan?", "response": "Consider your ability to repay, total costs, interest rates, and whether the loan suits your needs.", "category": "General Advice"
    },
    {
        "query": "Can I get a loan if I am self-employed?", "response": "Yes, but you may need to provide additional documents like bank statements or tax returns to prove your income.", "category": "Loan Eligibility"
    },
    {
        "query": "What documents are required for a loan application?", "response": "Typically, valid ID, proof of income, proof of address, and bank statements are required.", "category": "Loan Application"
    },
    {
        "query": "How long does loan approval take?", "response": "Loan approval times vary but can range from a few hours to several business days depending on the lender and loan type.", "category": "Loan Application"
    },
    { 
        "query": "What happens if I miss a loan payment?", "response": "Missed payments can result in late fees, damage to your credit score, and possible legal action.", "category": "Loan Costs & Repayment"
    },
    {
        "query": "Can I pay off my loan early?", "response": "Yes, many lenders allow early repayment, but some may charge an early settlement fee.", "category": "Loan Costs & Repayment"
    },
    {
        "query": "What is a secured loan?", "response": "A secured loan is backed by collateral like a car or property, which the lender can claim if you default.", "category": "Loan Products"
    },
    {
        "query": "What is an unsecured loan?", "response": "An unsecured loan does not require collateral but may have stricter qualification requirements.", "category": "Loan Products"
    },
    {
        "query": "What is the difference between principal and interest?", "response": "The principal is the amount you borrow; interest is the fee charged by the lender for borrowing that money.", "category": "Interest Rates"
    },
    {
        "query": "Can I apply for a loan if I have bad credit?", "response": "Yes, but your options may be limited, and you may face higher interest rates or additional requirements.", "category": "Loan Eligibility"
    },
    {
        "query": "What is debt consolidation?", "response": "Debt consolidation involves combining multiple debts into a single loan with one monthly payment, often at a lower interest rate.", "category": "Existing Loans"
    },
    {
        "query": "What should I watch out for when comparing loans?", "response": "Compare total costs, interest rates, fees, repayment terms, and penalties for early repayment.", "category": "General Advice"
    },
    {
        "query": "What are my options if I can't repay my loan?", "response": "Contact your lender immediately; options may include payment arrangements, restructuring, or debt counselling.", "category": "Loan Costs & Repayment"
    },
]

# Initialize clients
qdrant = QdrantClient(url=QDRANT_URL)
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def upsert_faq_points():
    print(f"🔍 Checking if collection '{COLLECTION_NAME}' exists and needs populating...")

    if not qdrant.collection_exists(COLLECTION_NAME):
        raise RuntimeError(f"Collection '{COLLECTION_NAME}' does not exist. Run collection init first.")

    info = qdrant.get_collection(collection_name=COLLECTION_NAME)
    if info.points_count and info.points_count > 0:
        print(f"ℹ️ Collection '{COLLECTION_NAME}' already populated with {info.points_count} points.")
        return

    print(f"🚀 Inserting {len(faq_data)} points into '{COLLECTION_NAME}'...")
    points = []

    for idx, item in enumerate(faq_data, 1):
        vector = embeddings.embed_query(item["query"])
        payload = {
            "category": item["category"],
            "client_id": "core_faq",
            "location": "system",
            "persona": "system",
            "query": item["query"],
            "response": item["response"],
            "timestamp": "00:00"
        }
        points.append(PointStruct(id=str(uuid4()), vector=vector, payload=payload))

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"✅ Successfully upserted {len(points)} FAQ entries.")

if __name__ == "__main__":
    upsert_faq_points()
