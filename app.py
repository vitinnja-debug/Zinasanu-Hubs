import streamlit as st
import os
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# 1. Konfigurējam lapas vizuālo izskatu
st.set_page_config(page_title="Zināšanu Hubs", page_icon="🤖", layout="centered")
st.title("🤖 Viedais MI zināšanu meklētājs 'Zināšanu Hubs'")
st.write("Uzdod jautājumu dabīgā latviešu valodā par Liepājas pašvaldības noteikumiem.")

# Šeit tiek paņemta OpenAI API atslēga no Streamlit secrets drošībai
API_KEY = st.secrets.get("OPENAI_API_KEY", "TAVA_OPENAI_API_ATSLĒGA_ŠEIT")

# 2. Inicializējam vektoru datubāzi lokāli
client = chromadb.Client()
embedding_fn = embedding_functions.DefaultEmbeddingFunction()
collection = client.get_or_create_collection(
    name="liepaja_docs_v4",
    embedding_function=embedding_fn
)
DATA_DIR = "data"

# 3. Funkcija PDF failu apstrādei un ielādei datubāzē
@st.cache_resource
def load_and_index_pdfs():
    if not os.path.exists(DATA_DIR):
        return "Mape 'data' nav atrasta!"
        
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pdf')]
    if not pdf_files:
        return "Mapē 'data' nav PDF failu!"
        
    # Pārbaudām, vai datubāzē jau ir dati, lai izvairītos no dubultas indeksēšanas
    existing_count = collection.count()
    if existing_count > 0:
        return f"Sistēma gatava darbam! Datubāzē jau ir indeksēti {existing_count} fragmenti."

    doc_id = 0
    for file_name in pdf_files:
        file_path = os.path.join(DATA_DIR, file_name)
        reader = PdfReader(file_path)
        
        for page_num, page in enumerate(reader.pages):
            # Izgūstam tekstu no lapas
            pdf_txt = page.extract_text()
            if not pdf_txt or len(pdf_txt.strip()) < 20:
                continue
                
            # Sadalām tekstā pa atsevišķām rindiņām
            lines = [line.strip() for line in pdf_txt.split('\n') if line.strip()]
            
            # Apvienojam rindiņas fragmentos pa 12 rindiņām
            chunk_size = 12
            paragraphs = [" ".join(lines[i:i + chunk_size]) for i in range(0, len(lines), chunk_size)]
            
            # Saglabājam izveidotos blokus datubāzē
            for p in paragraphs:
                if len(p.strip()) > 30:
                    collection.add(
                        documents=[p.strip()],
                        metadatas=[{"source": file_name, "page": page_num + 1}],
                        ids=[f"id_{doc_id}"]
                    )
                    doc_id += 1
                    
    return f"Sistēma veiksmīgi apstrādāja un indeksēja {len(pdf_files)} dokumentus!"

# Palaižam indeksēšanu fona režīmā ar ielādes indikatoru
with st.spinner("Sistēma indeksē Liepājas pašvaldības dokumentus..."):
    status_msg = load_and_index_pdfs()
st.success(status_msg)

# 4. Lietotāja meklēšanas saskarne
user_query = st.text_input(
    "Ievadiet savu jautājumu šeit:", 
    placeholder="Piemēram: Kāda ir rīcība ar noklīdušiem dzīvniekiem?"
)

if user_query:
    with st.spinner("Meklēju atbildi dokumentos..."):
        # Semantiskā meklēšana vektoru datubāzē (atlasām 7 labākos fragmentus)
        results = collection.query(query_texts=[user_query], n_results=7)
        
        if results and results.get('documents') and len(results['documents'][0]) > 0:
            context_chunks = results['documents'][0]
            metadatas = results['metadatas'][0]
            
            # Apvienojam atrasto kontekstu vienā tekstā
            context_text = "\n---\n".join(context_chunks)
            
            # UZLABOTS PROMPT: Elastīgāka instrukcija, kas ļauj MI analizēt atrasto saturu, bet aizliedz fantazēt
            system_prompt = (
                "Tu esi profesionāls Liepājas pašvaldības asistents. Izskati sniegtos dokumentu fragmentus un "
                "atbildi uz lietotāja jautājumu, balstoties uz šo informāciju. Formulē skaidru un loģisku atbildi latviešu valodā. "
                "Ja sniegtajos fragmentos vispār nav minēta informācija par uzdoto tēmu, tikai tad atbildi: "
                "'Dokumentos šādas informācijas nav.' Nekad neizdomā neesošus faktus un skaitļus."
            )
            
            user_prompt = f"Konteksts no dokumentiem:\n{context_text}\n\nJautājums:\n{user_query}"
            
            # Saziņa ar OpenAI
            if API_KEY == "TAVA_OPENAI_API_ATSLĒGA_ŠEIT" or not API_KEY:
                st.warning("Lai saņemtu MI formulētu atbildi, kodā vai st.secrets nepieciešams ievadīt derīgu OpenAI API atslēgu.")
                
                st.subheader("Atrastie dokumentu fragmenti (bez MI analīzes):")
                for i, chunk in enumerate(context_chunks):
                    st.info(f"**Avots:** {metadatas[i]['source']} ({metadatas[i]['page']}. lpp)\n\n{chunk}")
            else:
                try:
                    ai_client = OpenAI(api_key=API_KEY)
                    response = ai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.2  # Nedaudz pacelta temperatūra elastīgākai valodas formulēšanai
                    )
                    
                    # Izvadām viedo atbildi
                    st.subheader("✨ Viedā atbilde:")
                    st.write(response.choices[0].message.content)
                    
                    # Izvadām precīzos avotus nolaižamos blokos (Expander)
                    st.subheader("📄 Precīzie avoti:")
                    for i in range(len(context_chunks)):
                        source_file = metadatas[i].get('source', 'Nezināms fails')
                        page_num = metadatas[i].get('page', '-')
                        doc_text = context_chunks[i]
                        
                        with st.expander(f"Fails: {source_file} - {page_num}. lpp."):
                            st.write(f"*{doc_text}*")
                            
                except Exception as e:
                    st.error(f"Sistēmas kļūda (OpenAI API): {e}")
        else:
            st.error("Vektoru datubāzē netika atrasts neviens atbilstošs fragments.")