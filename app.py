from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import uuid
import chromadb
import json
import requests
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
from typing import List, Optional
import warnings

# Suppress warnings that are not critical for this application
warnings.filterwarnings("ignore", message="USER_AGENT environment variable not set")

# --- Initialize Flask App ---
app = Flask(__name__)
CORS(app) 

# --- Define the Strict Data Structure (Pydantic Model) ---
class JobDetails(BaseModel):
    role: Optional[str] = Field(default=None, description="The name of the job role or title.")
    experience: Optional[List[str]] = Field(default_factory=list, description="A list of key experience requirements mentioned in the job description.")
    skills: Optional[List[str]] = Field(default_factory=list, description="A list of specific skills, technologies, or qualifications required for the job.")
    description: Optional[str] = Field(default=None, description="A concise summary of the job's main responsibilities.")

# --- 1. SETUP THE LLM (and other one-time setups) ---
llm = ChatGroq(
    temperature=0.0,
    groq_api_key='enter api key here',
    model="llama-3.1-8b-instant",
)

client = chromadb.PersistentClient('vectorstore')
collection = client.get_or_create_collection(name="portfolio")

# Populate ChromaDB if it's empty
if not collection.count():
    print("Populating vector database with portfolio projects...")
    try:
        df = pd.read_csv("my_portfolio.csv")
        for _, row in df.iterrows():
            collection.add(
                documents=[row["Techstack"]], 
                metadatas=[{"links": row["Links"]}],
                ids=[str(uuid.uuid4())]
            )
        print("Database populated.")
    except FileNotFoundError:
        print("Warning: 'my_portfolio.csv' not found. Cannot populate database.")

# --- API Endpoint Definition ---
@app.route('/generate-email', methods=['POST'])
def generate_email_endpoint():
    data = request.get_json()
    job_url = data.get('url')

    if not job_url:
        return jsonify({"error": "URL is required"}), 400

    try:
        # --- 2. SCRAPE THE JOB POSTING ---
        print(f"Scraping the job posting from the URL: {job_url}")
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Edg/126.0.0.0'
        }
        response = requests.get(job_url, headers=headers, timeout=15)
        response.raise_for_status()
        
        page_html = response.text
        soup = BeautifulSoup(page_html, 'html.parser')
        page_data = soup.body.get_text(separator=' ', strip=True)
        print("Scraping and text extraction successful.")

        # --- 3. SPLIT TEXT ---
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=8000, chunk_overlap=200)
        chunks = text_splitter.split_text(page_data)
        print(f"Document split into {len(chunks)} chunks.")

        # --- 4. EXTRACT JOB DETAILS ---
        print("\nExtracting job details...")
        pydantic_parser = PydanticOutputParser(pydantic_object=JobDetails)
        format_instructions = pydantic_parser.get_format_instructions()
        prompt_extract = PromptTemplate(
            template="""
            You are an expert job description parser. Your task is to analyze the provided text from a job posting page and extract the key details for the main job.
            Your response MUST follow the exact format instructions below. Do not add any explanation or other text.
            If a field like 'skills' or 'experience' is not explicitly mentioned, return an empty list for it.

            {format_instructions}

            JOB POSTING TEXT:
            {page_data}
            """,
            input_variables=["page_data"],
            partial_variables={"format_instructions": format_instructions},
        )
        chain_extract = prompt_extract | llm | pydantic_parser
        job = chain_extract.invoke(input={'page_data': chunks[0]})
        print("Successfully parsed job details.")

        # --- 5. QUERY VECTOR DB ---
        links = []
        if job and job.skills:
            print("\nQuerying database for relevant projects...")
            nested_links = collection.query(
                query_texts=job.skills, 
                n_results=2
            ).get('metadatas', [])
            
            unique_links = set()
            if nested_links:
                for result_list in nested_links:
                    for item in result_list:
                        if item and 'links' in item:
                            unique_links.add(item['links'])
            links = list(unique_links)
            print(f"Found relevant links: {links}")
        else:
            print("\nWarning: No specific skills were extracted.")

        # --- 6. GENERATE EMAIL ---
        print("\nGenerating the cold email...")
        # --- FIX: Corrected the conflicting name in the prompt ---
        prompt_email = PromptTemplate.from_template(
            """
            ### JOB DESCRIPTION:
            {job_description}
            ### INSTRUCTION:
            You are Ankur, a business development executive at AtliQ. AtliQ is an AI & Software Consulting company.
            Your job is to write a concise, professional cold email to a potential client about the job above,
            describing how AtliQ's capabilities align with their needs.
            Subtly include the most relevant links from this list to showcase AtliQ's portfolio: {link_list}
            Remember you are Ankur from AtliQ. Do not provide a preamble.
            ### EMAIL (NO PREAMBLE):
            """
        )
        chain_email = prompt_email | llm
        email_res = chain_email.invoke({"job_description": job.model_dump_json(), "link_list": links})

        # --- 7. RETURN RESULT TO THE FRONTEND ---
        return jsonify({"email": email_res.content, "job_details": job.model_dump()})

    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return jsonify({"error": str(e)}), 500

# --- This runs the Flask App ---
if __name__ == '__main__':
    app.run(debug=True, port=5001)
