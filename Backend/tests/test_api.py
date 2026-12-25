import base64
import shutil
import tempfile
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from rest_framework.test import APITestCase

from Utils.ML_Interface import INSTRUMENTS, MODELS

AUDIO = Path(__file__).parent / "audio"
MEDIA = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=MEDIA)
class ApiTest(APITestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(MEDIA, ignore_errors=True)

    def upload(self, content, name="clip.wav"):
        response = self.client.post("/api/upload/", {"file": SimpleUploadedFile(name, content)})
        self.assertEqual(response.status_code, 201)
        return response.data["audio_id"]

    def test_upload_and_identify(self):
        audio = self.upload((AUDIO / "chajchas.wav").read_bytes())
        for classifier in ("cnn", "ensemble"):
            with self.subTest(classifier=classifier):
                response = self.client.get(f"/api/identify/{audio}/", {"model": classifier})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.data["instrument"], "Chajchas")
                self.assertEqual(response.data["instruments"], INSTRUMENTS)
                self.assertEqual(len(response.data["probabilities"]), 12)
                self.assertEqual(response.data["model_used"], classifier)
                for picture in ("spectrogram", "waveform"):
                    self.assertTrue(base64.b64decode(response.data[picture]).startswith(b"\x89PNG"))

    def test_the_cnn_is_the_default(self):
        audio = self.upload((AUDIO / "ocarina.wav").read_bytes())
        response = self.client.get(f"/api/identify/{audio}/")
        self.assertEqual((response.data["instrument"], response.data["model_used"]), ("Ocarina", "cnn"))

    def test_clear_errors(self):
        self.assertEqual(self.client.post("/api/upload/").status_code, 400)
        self.assertEqual(self.client.get("/api/identify/999/").status_code, 404)
        audio = self.upload(b"this is not audio")
        self.assertEqual(self.client.get(f"/api/identify/{audio}/", {"model": "forest"}).status_code, 400)
        with self.assertLogs("Api.views", "ERROR"):
            self.assertEqual(self.client.get(f"/api/identify/{audio}/").status_code, 422)

    def test_the_svm_says_when_its_file_is_missing(self):
        if (MODELS / "svm_instrumentos.pkl").exists():
            self.skipTest("the SVM is here")
        audio = self.upload((AUDIO / "cajon.wav").read_bytes())
        response = self.client.get(f"/api/identify/{audio}/", {"model": "svm"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("svm_instrumentos.pkl", response.data["error"])
