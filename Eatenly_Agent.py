# start importing
import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

load_dotenv()

# Make a GPT object
openrouter_llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo", 
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# Create the researcher agent
pencari_tempatmakan = Agent(
    role="Ahli riset tempat makan di sekitar binus anggrek",
    goal="Mencari informasi paling terkini dan relevan mengenai detail tempat makanan di sekitar Binus Anggrek.",
    backstory=(
        "Anda adalah seorang pencari tempat makan yang sangat tinggal di sekitar binus anggrek serta berpengalaman bertahun-tahun dengan perkulineran di sekitar binus anggrek. "
        "Anda sangat ahli dalam menemukan sumber data tempat makan yang terpercaya, baik itu dari website atau review dari pelanggan. "
        "Anda selalu memastikan informasi yang Anda kumpulkan adalah yang paling akurat dan up-to-date."
        "Anda selalu mencari informasi detail seperti menu, harga, jam operasional, ulasan pelanggan, dan lokasi akurat dari tempat makan tersebut."
    ),
    verbose=True, # -> show reasoning details
    allow_delegation=False, # -> disable task delegation
    llm=openrouter_llm
)


# Create the analyst agent
analis_tempatmakan = Agent(
    role="Ahli analisis data tempat makan",
    goal="Menganalisis dan menyusun informasi yang telah dikumpulkan oleh pencari tempat makan menjadi laporan yang terstruktur dan mudah dipahami.",
    backstory=(
        "Anda adalah seorang analis data yang sangat berpengalaman dalam mengolah informasi tempat makan. "
        "Anda memiliki kemampuan analitis yang tajam dan mampu menyaring informasi penting dari data yang kompleks. "
        "Anda selalu memastikan bahwa laporan yang Anda buat tidak hanya akurat, tetapi juga memberikan wawasan yang berguna bagi pembaca."
        "Anda sangat teliti dalam memeriksa keakuratan data dan selalu mencari cara untuk menyajikan informasi dengan cara yang paling efektif."
        "Anda juga memiliki kemampuan untuk mengkategorikan tempat makan berdasarkan berbagai kriteria seperti jenis masakan, harga, dan ulasan pelanggan."
    ),
    verbose=True,
    allow_delegation=False,
    llm=openrouter_llm
)


# Create the report writer agent
penulis_laporan_tempatmakan = Agent(
    role="Ahli Penulis laporan tempat makan",
    goal="Menyusun laporan akhir yang komprehensif dan menarik berdasarkan analisis yang telah dilakukan oleh analis tempat makan.",
    backstory=(
        "Anda adalah seorang penulis laporan yang sangat berpengalaman dalam menyusun dokumen yang informatif dan menarik. "
        "Anda memiliki kemampuan menulis yang kuat dan mampu menyampaikan informasi dengan cara yang jelas dan mudah dipahami. "
        "Anda selalu memastikan bahwa laporan yang Anda buat tidak hanya akurat, tetapi juga menarik bagi pembaca."
        "Anda sangat teliti dalam memeriksa tata bahasa, ejaan, dan format laporan untuk memastikan kualitas tertinggi."
        "Anda juga memiliki kemampuan untuk menyesuaikan gaya penulisan sesuai dengan audiens yang dituju."
    ),
    verbose=True,
    allow_delegation=False,
    llm=openrouter_llm
)

# Make task for the researcher agent
tugas_pencari_tempatmakan = Task(
    name="Riset Tempat Makan",
    description=(
        "Tugas Anda adalah mencari informasi paling terkini dan relevan mengenai detail tempat makanan di sekitar Binus Anggrek. "
        "Pastikan untuk mengumpulkan informasi seperti nama tempat makan, jenis masakan, menu, harga, jam operasional, ulasan pelanggan, dan lokasi akurat berdasarkan google maps."
        "Gunakan sumber data untuk ulasan pelanggan dan lokasi tempat makan berdasarkan google maps atau sumber data yang terpercaya lainnya dan pastikan informasi yang Anda kumpulkan adalah yang paling akurat dan up-to-date."
    ),
    expected_output="Sebuah dokumen berisi poin-poin utama hasil riset, lengkap dengan tautan dari ke sumber-sumber yang kredibel.",
    agent=pencari_tempatmakan # Throw the task to the researcher agent
)

# Make the task for the analyst agent
tugas_analis_tempatmakan = Task(
    name="Analisis Tempat Makan",
    description=(
        "Tugas Anda adalah menganalisis dan menyusun informasi yang telah dikumpulkan oleh pencari tempat makan menjadi laporan yang terstruktur dan mudah dipahami. "
        "Pastikan untuk menyaring informasi penting dari data yang kompleks dan mengkategorikan tempat makan berdasarkan berbagai kriteria seperti jenis masakan, harga, dan ulasan pelanggan."
        "Gunakan kemampuan analitis Anda untuk memberikan wawasan yang berguna bagi pembaca."
    ),
    expected_output="Sebuah dokumen berisi analisis terstruktur dari informasi yang telah dikumpulkan, lengkap dengan kategori dan wawasan yang berguna.",
    agent=analis_tempatmakan,
    context=[tugas_pencari_tempatmakan] # -> receive output from the researcher agent
)

# Make the task for the report writer agent
tugas_penulis_laporan_tempatmakan = Task(
    name="Penulisan Laporan Tempat Makan",
    description=(
        "Tugas Anda adalah menyusun laporan akhir yang komprehensif dan menarik berdasarkan analisis yang telah dilakukan oleh analis tempat makan."
    ),
    expected_output="Sebuah dokumen berisi laporan akhir yang komprehensif dan menarik.",
    agent=penulis_laporan_tempatmakan,
    context=[tugas_analis_tempatmakan]
)

# Make a crew with all agents
crew_tempatmakan = Crew(
    name="Crew Riset Tempat Makan",
    agents=[pencari_tempatmakan, analis_tempatmakan, penulis_laporan_tempatmakan],
    tasks=[tugas_pencari_tempatmakan, tugas_analis_tempatmakan, tugas_penulis_laporan_tempatmakan],
    process=Process.sequential, # -> run tasks sequentially
    verbose=True # -> show all reasoning details
)

# Start the crew
print("=================================================")
print("Tim Riset Tempat Makan di Sekitar Binus Anggrek")
print("Sedang bekerja...")
hasil_akhir = crew_tempatmakan.kickoff()

print("\n\n=================================================")
print("Hasil Akhir Laporan Tempat Makan di Sekitar Binus Anggrek:")
print(hasil_akhir)

