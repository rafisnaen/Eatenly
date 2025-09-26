# Warning control
import warnings
warnings.filterwarnings('ignore')

from crewai import Agent, Task, Crew
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ambil API Key dari .env
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# Set OpenAI wrapper untuk Mistral
llm_mistral = ChatOpenAI(
    model="mistral-small",
    api_key=MISTRAL_API_KEY,
    base_url="https://api.mistral.ai/v1",
    temperature=0.7
)

# Create the researcher agent
pencari_tempatmakan = Agent(
    role="Ahli riset tempat makan di sekitar binus anggrek",
    goal="Mencari informasi paling terkini dan relevan mengenai detail tempat makanan di sekitar Binus Anggrek.",
    backstory=(
        "Anda adalah seorang pencari tempat makan yang tinggal di sekitar Binus Anggrek dan berpengalaman bertahun-tahun dengan perkulineran di area tersebut. "
        "Anda sangat ahli dalam menemukan sumber data tempat makan yang terpercaya, baik itu dari website atau review dari pelanggan. "
        "Anda selalu memastikan informasi yang Anda kumpulkan adalah yang paling akurat dan up-to-date. "
        "Anda selalu mencari informasi detail seperti menu, harga, jam operasional, ulasan pelanggan, dan lokasi akurat dari tempat makan tersebut."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm_mistral 
)

# Create the analyst agent
analis_tempatmakan = Agent(
    role="Ahli analisis data tempat makan",
    goal="Menganalisis dan menyusun informasi yang telah dikumpulkan oleh pencari tempat makan menjadi laporan yang terstruktur dan mudah dipahami.",
    backstory=(
        "Anda adalah seorang analis data yang berpengalaman dalam mengolah informasi tempat makan. "
        "Anda mampu menyaring informasi penting dari data kompleks. "
        "Anda selalu memastikan laporan yang Anda buat tidak hanya akurat, tetapi juga memberikan wawasan yang berguna. "
        "Anda mengkategorikan tempat makan berdasarkan jenis masakan, harga, dan ulasan pelanggan."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm_mistral
)

# Create the report writer agent
penulis_laporan_tempatmakan = Agent(
    role="Ahli Penulis laporan tempat makan",
    goal="Menyusun laporan akhir yang komprehensif dan menarik berdasarkan analisis yang telah dilakukan oleh analis tempat makan.",
    backstory=(
        "Anda adalah seorang penulis laporan yang sangat berpengalaman dalam menyusun dokumen informatif dan menarik. "
        "Anda memastikan laporan yang dibuat jelas, mudah dipahami, akurat, dan menarik bagi pembaca. "
        "Anda teliti dalam tata bahasa, ejaan, serta format laporan."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm_mistral
)

# Make the tasks
tugas_pencari_tempatmakan = Task(
    name="Riset Tempat Makan",
    description=(
        "Tugas Anda adalah mencari informasi paling terkini dan relevan mengenai detail tempat makanan di sekitar Binus Anggrek. "
        "Kumpulkan informasi: nama tempat makan, jenis masakan, menu, harga, jam operasional, ulasan pelanggan, dan lokasi akurat (berdasarkan Google Maps atau sumber kredibel)."
    ),
    expected_output="Sebuah dokumen berisi poin-poin utama hasil riset, lengkap dengan tautan sumber.",
    agent=pencari_tempatmakan
)

tugas_analis_tempatmakan = Task(
    name="Analisis Tempat Makan",
    description=(
        "Tugas Anda adalah menganalisis informasi yang telah dikumpulkan oleh pencari tempat makan. "
        "Susun menjadi laporan terstruktur, kategorikan berdasarkan jenis masakan, harga, dan ulasan pelanggan."
    ),
    expected_output="Sebuah dokumen berisi analisis terstruktur dengan kategori dan wawasan berguna.",
    agent=analis_tempatmakan
)

tugas_penulis_laporan_tempatmakan = Task(
    name="Penulisan Laporan Tempat Makan",
    description="Susun laporan akhir yang komprehensif dan menarik berdasarkan analisis tempat makan.",
    expected_output="Sebuah dokumen berisi laporan akhir yang komprehensif dan menarik.",
    agent=penulis_laporan_tempatmakan
)

# Crew setup
crew = Crew(
    agents=[pencari_tempatmakan, analis_tempatmakan, penulis_laporan_tempatmakan],
    tasks=[tugas_pencari_tempatmakan, tugas_analis_tempatmakan, tugas_penulis_laporan_tempatmakan],
    verbose=True
)

# Run
result = crew.kickoff(inputs={"topic": "Pencarian tempat makan di sekitar Binus Anggrek"})

from IPython.display import Markdown
Markdown(result)
