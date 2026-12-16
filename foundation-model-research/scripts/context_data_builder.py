#!/usr/bin/env python
"""Build reproducible synthetic seed corpora for the two configured contexts."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
import tempfile

from .context_policy import validate_context_id


def _document(
    index: int,
    context_id: str,
    domain: str,
    instruction: str,
    response: str,
    seed: int,
) -> dict:
    return {
        "document_id": f"{context_id}-synthetic-{seed}-{index:06d}",
        "context_id": context_id,
        "language": "id",
        "source": "project-generated",
        "license": "CC0-1.0",
        "approval_status": "approved",
        "consent_status": "not_applicable",
        "domain": domain,
        "quality_score": 0.8,
        "collection_date": date.today().isoformat(),
        "processing_status": "pending",
        "instruction": instruction,
        "response": response,
        "text": f"{instruction}\n{response}",
        "provenance": {
            "dataset_type": "synthetic",
            "generator": "deterministic_context_template",
            "seed": seed,
        },
    }


def build_context01(count: int, seed: int) -> list[dict]:
    """Create general-knowledge examples in Indonesian, not a third language track."""
    if count < 0:
        raise ValueError("count must not be negative")
    facts = {
        "science": (
            ("jantung", "sistem peredaran darah", "memompa darah untuk mengedarkan oksigen dan zat gizi"),
            ("paru-paru", "sistem pernapasan", "memungkinkan pertukaran oksigen dan karbon dioksida"),
            ("akar", "tumbuhan", "menyerap air dan mineral serta membantu menopang tumbuhan"),
            ("ginjal", "sistem ekskresi", "menyaring darah dan membantu mengatur keseimbangan cairan"),
            ("kulit", "tubuh manusia", "melindungi jaringan tubuh dan membantu mengatur suhu"),
            ("neuron", "sistem saraf", "mengirimkan sinyal melalui jaringan saraf"),
            ("otot", "sistem gerak", "berkontraksi untuk menghasilkan gerakan"),
            ("daun", "fotosintesis", "menangkap energi cahaya untuk membantu tumbuhan membuat gula"),
            ("lambung", "pencernaan", "mencampur makanan dan memulai pemecahan kimiawi"),
            ("sel darah merah", "peredaran darah", "membawa sebagian besar oksigen dengan bantuan hemoglobin"),
        ),
        "history": (
            ("perkembangan tulisan", "membantu manusia merekam informasi dan peristiwa"),
            ("penemuan mesin cetak", "memperluas penyebaran bahan tertulis"),
            ("Revolusi Industri", "mengubah produksi melalui penggunaan mesin dan pabrik"),
            ("perkembangan pertanian", "mendukung permukiman yang lebih menetap"),
            ("pembangunan jalur kereta", "mempercepat perjalanan dan pengangkutan barang"),
            ("telegraf", "memungkinkan pesan dikirim lebih cepat daripada perjalanan fisik"),
            ("pengembangan vaksin", "membantu mencegah sejumlah penyakit menular"),
            ("pelayaran samudra", "menghubungkan wilayah melalui perdagangan dan perjalanan"),
            ("perkembangan internet", "mempercepat pertukaran informasi lintas wilayah"),
            ("penemuan kompas magnetik", "membantu navigasi dengan menunjukkan arah utara magnetik"),
        ),
        "geography": (
            ("Pulau Kalimantan", "berada di Asia Tenggara dan wilayahnya terbagi antara beberapa negara"),
            ("Samudra Pasifik", "merupakan samudra terluas dan berada di antara Asia, Australia, dan Amerika"),
            ("Pegunungan Andes", "membentang di sepanjang sisi barat Amerika Selatan"),
            ("Sungai Nil", "mengalir ke utara melalui wilayah Afrika bagian timur laut"),
            ("Gurun Sahara", "membentang luas di Afrika bagian utara"),
            ("Danau Baikal", "terletak di Siberia dan merupakan danau air tawar yang sangat dalam"),
            ("Gunung Everest", "berada di kawasan Himalaya di perbatasan Nepal dan Tiongkok"),
            ("Selat Sunda", "memisahkan Pulau Jawa dan Pulau Sumatra"),
            ("Laut Mediterania", "terletak di antara Eropa, Afrika, dan Asia"),
            ("Dataran Tinggi Tibet", "berada di Asia dan dikelilingi rangkaian pegunungan tinggi"),
        ),
        "economics": (
            ("inflasi", "kenaikan harga barang dan jasa secara umum dalam suatu periode"),
            ("permintaan", "jumlah barang atau jasa yang ingin dibeli pada tingkat harga tertentu"),
            ("biaya peluang", "nilai alternatif terbaik yang dilepas saat membuat pilihan"),
            ("penawaran", "jumlah barang atau jasa yang bersedia dijual pada tingkat harga tertentu"),
            ("produktivitas", "perbandingan antara hasil produksi dan sumber daya yang digunakan"),
            ("tabungan", "bagian pendapatan yang tidak digunakan untuk konsumsi saat ini"),
            ("pajak", "pungutan wajib yang digunakan untuk membiayai kebutuhan publik"),
            ("pasar", "mekanisme yang mempertemukan pembeli dan penjual"),
            ("kelangkaan", "keadaan ketika sumber daya terbatas dibandingkan kebutuhan"),
            ("diversifikasi", "pembagian investasi atau kegiatan untuk mengurangi ketergantungan pada satu pilihan"),
        ),
        "technology": (
            ("algoritma pencarian", "menemukan data yang memenuhi kriteria tertentu"),
            ("jaringan komputer", "menghubungkan perangkat agar dapat bertukar data"),
            ("basis data", "menyimpan dan mengelola informasi secara terstruktur"),
            ("enkripsi", "mengubah informasi agar hanya pihak berwenang dapat membacanya"),
            ("sensor suhu", "mengukur perubahan suhu pada lingkungan atau perangkat"),
            ("sistem kendali versi", "mencatat perubahan berkas dan membantu kolaborasi"),
            ("kompresi data", "mengurangi ukuran data dengan metode tertentu"),
            ("antarmuka pemrograman", "menentukan cara perangkat lunak saling meminta layanan"),
            ("panel surya", "mengubah sebagian energi cahaya menjadi energi listrik"),
            ("komputasi awan", "menyediakan sumber daya komputasi melalui jaringan"),
        ),
    }
    prompts = {
        "science": tuple(
            template.format(name="{name}")
            for template in (
                "Apa fungsi utama {name}?",
                "Apa peran {name}?",
                "Jelaskan kegunaan {name}.",
                "Bagaimana {name} membantu sistem terkait?",
                "Mengapa {name} penting?",
                "Sebutkan fungsi {name}.",
                "Terangkan peran {name} dalam proses biologis.",
                "Apa yang dilakukan {name}?",
                "Bagaimana {name} berkontribusi pada tubuh atau proses tersebut?",
                "Jelaskan fungsi {name} secara ringkas.",
            )
        ),
        "history": tuple(
            template.format(name="{name}")
            for template in (
                "Mengapa {name} penting dalam sejarah?",
                "Apa dampak penting {name}?",
                "Jelaskan arti penting {name}.",
                "Perubahan apa yang berkaitan dengan {name}?",
                "Bagaimana {name} memengaruhi kehidupan manusia?",
                "Sebutkan satu pengaruh {name}.",
                "Apa yang berubah setelah {name} berkembang?",
                "Mengapa sejarawan mempelajari {name}?",
                "Apa hubungan {name} dengan perubahan masyarakat?",
                "Ringkaslah pengaruh {name}.",
            )
        ),
        "geography": tuple(
            template.format(name="{name}")
            for template in (
                "Di mana {name} berada?",
                "Bagaimana letak {name}?",
                "Sebutkan lokasi {name}.",
                "Di kawasan dunia mana {name} dapat ditemukan?",
                "Jelaskan lokasi geografis {name}.",
                "Apa wilayah yang menjadi tempat {name}?",
                "Di mana posisi {name} secara umum?",
                "Sebutkan kawasan yang berkaitan dengan {name}.",
                "Bagaimana posisi {name} terhadap wilayah sekitarnya?",
                "Terangkan letak {name} secara singkat.",
            )
        ),
        "economics": tuple(
            template.format(name="{name}")
            for template in (
                "Apa yang dimaksud dengan {name}?",
                "Jelaskan pengertian {name}.",
                "Bagaimana {name} didefinisikan?",
                "Terangkan arti istilah {name}.",
                "Apa makna {name} dalam ekonomi?",
                "Berikan definisi ringkas untuk {name}.",
                "Bagaimana menjelaskan konsep {name}?",
                "Apa inti dari konsep {name}?",
                "Jelaskan konsep {name} dengan singkat.",
                "Apa arti istilah ekonomi {name}?",
            )
        ),
        "technology": tuple(
            template.format(name="{name}")
            for template in (
                "Untuk apa {name} digunakan?",
                "Apa kegunaan {name}?",
                "Jelaskan fungsi {name}.",
                "Masalah apa yang dibantu oleh {name}?",
                "Bagaimana {name} digunakan?",
                "Sebutkan tujuan penggunaan {name}.",
                "Apa peran {name} dalam teknologi?",
                "Jelaskan manfaat utama {name}.",
                "Dalam situasi apa {name} berguna?",
                "Apa yang dapat dilakukan dengan {name}?",
            )
        ),
    }
    rows = []
    for index in range(count):
        a = (seed + index * 17) % 97 + 1
        b = (seed + index * 29) % 89 + 1
        c = a + b
        slot = index % 6
        if slot == 0:
            question = f"Jika {a} ditambah {b} sama dengan {c}, berapakah hasilnya?"
            answer = f"Hasil penjumlahan {a} dan {b} adalah {c}."
            domain = "mathematics"
        elif slot == 1:
            sample = (index // 6)
            name, system, role = facts["science"][sample % 10]
            question = prompts["science"][sample // 10].format(name=name)
            answer = f"Dalam {system}, {name} berfungsi untuk {role}."
            domain = "science"
        elif slot == 2:
            sample = index // 6
            name, impact = facts["history"][sample % 10]
            question = prompts["history"][sample // 10].format(name=name)
            answer = f"{name} penting karena {impact}."
            domain = "history"
        elif slot == 3:
            sample = index // 6
            name, location = facts["geography"][sample % 10]
            question = prompts["geography"][sample // 10].format(name=name)
            answer = f"{name} {location}."
            domain = "geography"
        elif slot == 4:
            sample = index // 6
            name, definition = facts["economics"][sample % 10]
            question = prompts["economics"][sample // 10].format(name=name)
            answer = f"{name.capitalize()} adalah {definition}."
            domain = "economics"
        else:
            sample = index // 6
            name, purpose = facts["technology"][sample % 10]
            question = prompts["technology"][sample // 10].format(name=name)
            answer = f"{name.capitalize()} digunakan untuk {purpose}."
            domain = "technology"
        rows.append(
            _document(index, "general", domain, question, answer, seed)
        )
    return rows


def build_context02(count: int, seed: int) -> list[dict]:
    """Create Indonesian language-specialization examples with varied forms."""
    if count < 0:
        raise ValueError("count must not be negative")
    examples = {
        "grammar": (
            ("Rina membaca buku.", "Subjek Rina melakukan tindakan membaca terhadap objek buku."),
            ("Budi membeli roti.", "Subjek Budi melakukan tindakan membeli terhadap objek roti."),
            ("Mereka menanam pohon.", "Subjek mereka melakukan tindakan menanam terhadap objek pohon."),
            ("Sari menulis surat.", "Subjek Sari melakukan tindakan menulis terhadap objek surat."),
            ("Para siswa membersihkan kelas.", "Subjek para siswa melakukan tindakan membersihkan terhadap objek kelas."),
            ("Ibu memasak sayur.", "Subjek ibu melakukan tindakan memasak terhadap objek sayur."),
            ("Petani memanen padi.", "Subjek petani melakukan tindakan memanen terhadap objek padi."),
            ("Dina menggambar pemandangan.", "Subjek Dina melakukan tindakan menggambar terhadap objek pemandangan."),
            ("Tim menyusun rencana.", "Subjek tim melakukan tindakan menyusun terhadap objek rencana."),
            ("Anak itu membuka jendela.", "Subjek anak itu melakukan tindakan membuka terhadap objek jendela."),
        ),
        "morphology": (
            ("berjalan", "Awalan ber- pada jalan membentuk verba yang menyatakan kegiatan berjalan."),
            ("membaca", "Awalan meN- pada baca membentuk verba aktif membaca."),
            ("ditulis", "Awalan di- pada tulis membentuk verba pasif."),
            ("tertinggi", "Awalan ter- pada tinggi dapat menyatakan tingkat paling tinggi."),
            ("keindahan", "Konfiks ke-an pada indah membentuk nomina yang menyatakan sifat atau keadaan."),
            ("pelukis", "Awalan pe- pada lukis dapat membentuk nomina yang merujuk pelaku."),
            ("perjalanan", "Konfiks per-an pada jalan membentuk nomina yang berkaitan dengan kegiatan bepergian."),
            ("bermain", "Awalan ber- pada main membentuk verba melakukan permainan."),
            ("makanan", "Akhiran -an pada makan membentuk nomina yang dapat merujuk sesuatu untuk dimakan."),
            ("terbuka", "Awalan ter- pada buka dapat menyatakan keadaan sudah terbuka."),
        ),
        "semantics": (
            ("ringan dalam “Tugas itu terasa ringan”", "Ringan berarti tidak sulit atau tidak membebani."),
            ("kepala dalam “Ia menjadi kepala sekolah”", "Kepala merujuk pada pemimpin atau orang yang mengepalai sekolah."),
            ("panas dalam “Suasana rapat menjadi panas”", "Panas menggambarkan suasana yang tegang, bukan suhu tinggi."),
            ("buah dalam “Ia menjadi buah bibir”", "Buah bibir berarti bahan pembicaraan banyak orang."),
            ("dalam dalam “Pengetahuannya sangat dalam”", "Dalam berarti luas atau mendalam, bukan ukuran jarak fisik."),
            ("tajam dalam “Analisisnya tajam”", "Tajam berarti cermat dan mampu melihat persoalan penting."),
            ("manis dalam “Suaranya terdengar manis”", "Manis menggambarkan suara yang menyenangkan atau lembut."),
            ("tinggi dalam “Ia memiliki cita-cita tinggi”", "Tinggi berarti besar atau mulia dalam konteks cita-cita."),
            ("jalan dalam “Masalah itu memiliki jalan keluar”", "Jalan keluar berarti solusi untuk menyelesaikan masalah."),
            ("akar dalam “Akar masalah perlu dicari”", "Akar berarti sumber atau penyebab utama masalah."),
        ),
        "pragmatics": (
            ("“Silakan masuk”", "Ungkapan itu biasanya menyampaikan izin atau ajakan yang santun."),
            ("“Bisa tutup pintunya?”", "Dalam konteks permintaan, kalimat itu meminta seseorang menutup pintu."),
            ("“Terima kasih atas bantuannya”", "Tuturan itu menyatakan penghargaan kepada orang yang membantu."),
            ("“Hati-hati di jalan”", "Tuturan itu menunjukkan perhatian dan harapan agar perjalanan aman."),
            ("“Sudah malam, ya”", "Bergantung pada situasi, tuturan itu dapat menjadi isyarat untuk mengakhiri kunjungan."),
            ("“Boleh saya bertanya?”", "Tuturan itu merupakan permintaan izin sebelum mengajukan pertanyaan."),
            ("“Wah, rapi sekali mejamu”", "Tuturan itu dapat menjadi pujian terhadap kerapian meja."),
            ("“Tolong sampaikan pesan ini”", "Kata tolong menandai permintaan bantuan secara santun."),
            ("“Maaf, saya terlambat”", "Tuturan itu menyampaikan permintaan maaf atas keterlambatan."),
            ("“Silakan duduk”", "Tuturan itu menawarkan tempat duduk dengan cara yang sopan."),
        ),
        "vocabulary": (
            ("cermat", "Padanan yang sesuai antara lain teliti dan saksama, bergantung pada konteks."),
            ("cepat", "Padanan yang dapat digunakan ialah lekas atau segera, sesuai konteks."),
            ("indah", "Padanan yang dekat ialah elok atau cantik, bergantung pada benda yang dibahas."),
            ("hemat", "Padanan yang sesuai ialah irit atau tidak boros."),
            ("gembira", "Padanan yang dapat digunakan ialah senang atau bahagia."),
            ("sulit", "Padanan yang dekat ialah sukar atau tidak mudah."),
            ("luas", "Padanan yang sesuai ialah lebar atau lapang, sesuai konteks."),
            ("jujur", "Padanan yang dekat ialah tulus atau berkata benar."),
            ("sunyi", "Padanan yang dapat digunakan ialah sepi atau hening."),
            ("bijaksana", "Padanan yang dekat ialah arif atau penuh pertimbangan."),
        ),
        "conversation": (
            ("“Apa kabar?”", "Contoh jawaban informal: “Baik, terima kasih. Kamu bagaimana?”"),
            ("“Terima kasih sudah menunggu.”", "Jawaban santun: “Sama-sama, tidak masalah.”"),
            ("“Boleh minta bantuan?”", "Jawaban yang ramah: “Tentu, bantuan apa yang diperlukan?”"),
            ("“Sampai jumpa besok.”", "Jawaban yang sesuai: “Sampai jumpa, semoga harimu menyenangkan.”"),
            ("“Permisi, di mana halte terdekat?”", "Jawaban informatif dapat menunjukkan arah menuju halte."),
            ("“Maaf mengganggu.”", "Respons santun: “Tidak apa-apa, ada yang bisa saya bantu?”"),
            ("“Selamat pagi.”", "Balasan sapaan yang sesuai: “Selamat pagi.”"),
            ("“Apakah kursi ini kosong?”", "Jawaban langsung dapat berupa “Ya, silakan duduk” atau “Maaf, sudah ada yang menempati.”"),
            ("“Bisa ulangi sekali lagi?”", "Respons yang membantu ialah mengulangi informasi dengan jelas."),
            ("“Senang bertemu dengan Anda.”", "Balasan sopan: “Saya juga senang bertemu dengan Anda.”"),
        ),
        "formal_writing": (
            ("“Kami bakal kirim berkasnya besok.”", "Ragam formal: “Kami akan mengirimkan berkas tersebut besok.”"),
            ("“Aku mau tanya soal jadwal.”", "Ragam formal: “Saya ingin menanyakan jadwal tersebut.”"),
            ("“Tolong kasih tahu hasilnya.”", "Ragam formal: “Mohon informasikan hasilnya.”"),
            ("“Kita nggak bisa datang.”", "Ragam formal: “Kami tidak dapat hadir.”"),
            ("“Berkasnya udah diterima.”", "Ragam formal: “Berkas tersebut telah diterima.”"),
            ("“Saya butuh data itu sekarang.”", "Ragam formal: “Saya memerlukan data tersebut saat ini.”"),
            ("“Mereka lagi rapat.”", "Ragam formal: “Mereka sedang mengikuti rapat.”"),
            ("“Jangan lupa kirim lampirannya.”", "Ragam formal: “Mohon jangan lupa mengirimkan lampirannya.”"),
            ("“Kami bakal bahas masalah ini.”", "Ragam formal: “Kami akan membahas permasalahan ini.”"),
            ("“Bisa kirim ulang filenya?”", "Ragam formal: “Mohon kirimkan kembali berkas tersebut.”"),
        ),
        "informal_writing": (
            ("“Saya tidak mengetahui hal tersebut.”", "Versi santai: “Aku belum tahu soal itu.”"),
            ("“Saya akan berangkat sekarang.”", "Versi santai: “Aku berangkat sekarang, ya.”"),
            ("“Apakah kamu sudah makan?”", "Versi santai: “Kamu udah makan belum?”"),
            ("“Terima kasih atas bantuannya.”", "Versi santai: “Makasih banyak sudah bantu.”"),
            ("“Saya sedang menunggu teman.”", "Versi santai: “Aku lagi nunggu teman.”"),
            ("“Mari kita berbicara nanti.”", "Versi santai: “Nanti kita ngobrol lagi, ya.”"),
            ("“Saya tidak dapat hadir hari ini.”", "Versi santai: “Hari ini aku nggak bisa datang.”"),
            ("“Apakah kamu ingin ikut?”", "Versi santai: “Kamu mau ikut nggak?”"),
            ("“Saya merasa sangat lelah.”", "Versi santai: “Aku capek banget.”"),
            ("“Tolong tunggu sebentar.”", "Versi santai: “Tunggu sebentar, ya.”"),
        ),
    }
    prompt_templates = {
        "grammar": (
            "Apa pola transitif pada kalimat “{item}”?",
            "Identifikasi unsur pelaku dan sasaran pada “{item}”.",
            "Jelaskan hubungan verba dan objek dalam “{item}”.",
            "Objek apa yang menerima tindakan pada kalimat “{item}”?",
            "Bagaimana struktur kalimat “{item}”?",
            "Tinjau verba pada contoh “{item}”; apakah objeknya tampak?",
            "Uraikan fungsi subjek dan objek dalam “{item}”.",
            "Apa yang ditunjukkan contoh kalimat “{item}”?",
        ),
        "morphology": (
            "Jelaskan proses pembentukan kata “{item}”.",
            "Apa makna imbuhan pada kata “{item}”?",
            "Uraikan bentuk kata “{item}” dari sisi morfologi.",
            "Bagaimana kata “{item}” terbentuk?",
            "Identifikasi imbuhan dalam “{item}” dan jelaskan fungsinya.",
            "Apa perubahan bentuk atau makna pada “{item}”?",
            "Jelaskan hubungan kata dasar dengan “{item}”.",
            "Apa yang dapat dipelajari dari bentukan “{item}”?",
        ),
        "semantics": (
            "Apa makna ungkapan {item}?",
            "Tafsirkan makna kata dalam konteks {item}.",
            "Bagaimana kata digunakan pada contoh {item}?",
            "Apakah makna pada {item} bersifat harfiah?",
            "Jelaskan makna kontekstual pada {item}.",
            "Apa arti yang dimaksud dalam contoh {item}?",
            "Uraikan pergeseran makna pada {item}.",
            "Mengapa konteks penting untuk memahami {item}?",
        ),
        "pragmatics": (
            "Apa maksud pragmatis dari tuturan {item}?",
            "Tafsirkan tujuan penutur saat mengatakan {item}.",
            "Bagaimana pendengar dapat memahami {item}?",
            "Fungsi komunikasi apa yang tampak pada {item}?",
            "Jelaskan maksud tuturan {item} dalam interaksi.",
            "Apa respons yang mungkin sesuai dengan {item}?",
            "Apakah {item} dapat memiliki maksud selain arti harfiahnya?",
            "Uraikan konteks yang memengaruhi makna {item}.",
        ),
        "vocabulary": (
            "Apa padanan kata untuk “{item}”?",
            "Sebutkan sinonim yang sesuai bagi “{item}”.",
            "Kata apa yang maknanya dekat dengan “{item}”?",
            "Berikan satu atau dua padanan “{item}”.",
            "Bagaimana menjelaskan arti kata “{item}” dengan sinonim?",
            "Pilih kosakata yang searti dengan “{item}”.",
            "Apa pilihan kata lain untuk “{item}”?",
            "Sebutkan kata yang dapat menggantikan “{item}” sesuai konteks.",
        ),
        "conversation": (
            "Bagaimana merespons tuturan {item} dengan santun?",
            "Berikan jawaban yang sesuai untuk {item}.",
            "Apa respons percakapan yang wajar terhadap {item}?",
            "Susun balasan yang ramah untuk {item}.",
            "Bagaimana melanjutkan percakapan setelah {item}?",
            "Apa jawaban singkat yang cocok untuk {item}?",
            "Tulis respons yang membantu terhadap {item}.",
            "Berikan contoh balasan alami untuk {item}.",
        ),
        "formal_writing": (
            "Ubah kalimat {item} menjadi ragam formal.",
            "Tulis versi baku dari ungkapan {item}.",
            "Bagaimana menyampaikan {item} secara formal?",
            "Sunting {item} agar sesuai untuk surat resmi.",
            "Alihkan {item} ke bahasa Indonesia formal.",
            "Buat kalimat resmi dengan makna yang sama seperti {item}.",
            "Perbaiki ragam bahasa pada {item} untuk konteks formal.",
            "Tuliskan kembali {item} dengan pilihan kata resmi.",
        ),
        "informal_writing": (
            "Buat versi percakapan santai dari {item}.",
            "Ubah {item} menjadi ragam informal.",
            "Bagaimana menyampaikan {item} kepada teman?",
            "Tulis versi akrab dari kalimat {item}.",
            "Alihkan {item} ke percakapan sehari-hari.",
            "Susun ulang {item} dengan gaya santai.",
            "Buat ungkapan lisan yang setara dengan {item}.",
            "Bagaimana mengucapkan {item} secara kasual?",
        ),
    }
    rows = []
    for index in range(count):
        domain = tuple(examples)[index % len(examples)]
        occurrence = index // len(examples)
        item, response = examples[domain][occurrence % 10]
        prompt = prompt_templates[domain][occurrence // 10].format(item=item)
        rows.append(_document(index, "indonesia", domain, prompt, response, seed))
    return rows


def _write_dataset(
    root: Path,
    context_id: str,
    rows: list[dict],
    seed: int,
) -> dict:
    context_id = validate_context_id(context_id)
    dataset_id = f"{context_id}-synthetic-v1"
    output_dir = root / context_id / dataset_id
    if output_dir.exists():
        raise FileExistsError(f"Dataset output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "dataset_id": dataset_id,
        "filename": "documents.jsonl",
        "source": "project-generated",
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "consent_status": "not_applicable",
        "approval_status": "approved",
        "approved_by": "project-owner",
        "approval_timestamp": generated_at,
        "permitted_usage": ["model_training"],
        "context_id": context_id,
        "dataset_type": "synthetic",
        "seed": seed,
        "document_count": len(rows),
    }
    with tempfile.TemporaryDirectory(
        prefix=f".{dataset_id}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        with (staging / "documents.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as destination:
            for row in rows:
                destination.write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return {
        "context_id": context_id,
        "dataset_id": dataset_id,
        "document_count": len(rows),
        "directory": str(output_dir),
        "dataset_type": "synthetic",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--general-count", type=int, default=600)
    parser.add_argument("--indonesian-count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.general_count < 0 or args.indonesian_count < 0:
        parser.error("document counts must not be negative")
    try:
        result = [
            _write_dataset(
                args.output_dir,
                "general",
                build_context01(args.general_count, args.seed),
                args.seed,
            ),
            _write_dataset(
                args.output_dir,
                "indonesia",
                build_context02(args.indonesian_count, args.seed),
                args.seed,
            ),
        ]
    except (FileExistsError, ValueError) as error:
        parser.exit(1, f"Context data build failed: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
