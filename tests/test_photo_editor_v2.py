"""
Tests: Photo Editor v2 - New Operations (Collage, Compositing, Beauty, etc.)
"""

import os
import time
import unittest
import tempfile
from PIL import Image, ImageDraw

from tools.photo_editor import PhotoEditor, FilterPreset


class TestPhotoEditorCollage(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self, color=(200, 150, 100), size=(100, 80)):
        img = Image.new("RGB", size, color)
        path = os.path.join(self.temp_dir, f"test_{int(time.time())}_{color[0]}.png")
        img.save(path)
        return path

    def test_criar_colagem_2x2(self):
        paths = [self._create_test_image((255, 0, 0)), self._create_test_image((0, 255, 0)),
                 self._create_test_image((0, 0, 255)), self._create_test_image((255, 255, 0))]
        result = self.editor.criar_colagem(paths, "2x2", (400, 400))
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "criar_colagem")
        self.assertIsNotNone(result.output_path)
        self.assertTrue(os.path.exists(result.output_path))

    def test_criar_colagem_3x1(self):
        paths = [self._create_test_image() for _ in range(3)]
        result = self.editor.criar_colagem(paths, "3x1", (600, 200))
        self.assertTrue(result.success)

    def test_criar_colagem_template_invalido(self):
        paths = [self._create_test_image() for _ in range(2)]
        result = self.editor.criar_colagem(paths, "invalido", (400, 400))
        self.assertFalse(result.success)

    def test_criar_colagem_poucas_imagens(self):
        paths = [self._create_test_image()]
        result = self.editor.criar_colagem(paths, "2x2", (400, 400))
        self.assertFalse(result.success)

    def test_criar_colagem_com_borda(self):
        paths = [self._create_test_image() for _ in range(4)]
        result = self.editor.criar_colagem(paths, "2x2", (400, 400),
                                            border_color="#FF0000", border_width=4)
        self.assertTrue(result.success)

    def test_criar_colagem_com_border_radius(self):
        paths = [self._create_test_image() for _ in range(4)]
        result = self.editor.criar_colagem(paths, "2x2", (400, 400),
                                            border_radius=20)
        self.assertTrue(result.success)

    def test_criar_colagem_big_left(self):
        paths = [self._create_test_image() for _ in range(3)]
        result = self.editor.criar_colagem(paths, "big_left", (600, 400))
        self.assertTrue(result.success)

    def test_criar_colagem_4x4(self):
        paths = [self._create_test_image() for _ in range(16)]
        result = self.editor.criar_colagem(paths, "4x4", (800, 800))
        self.assertTrue(result.success)


class TestPhotoEditorCompositing(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_scene(self, size=(300, 200)):
        img = Image.new("RGB", size, (100, 150, 200))
        path = os.path.join(self.temp_dir, "scene.png")
        img.save(path)
        return path

    def _create_person(self, size=(50, 100)):
        img = Image.new("RGBA", size, (255, 0, 0, 255))
        path = os.path.join(self.temp_dir, "person.png")
        img.save(path)
        return path

    def test_foto_colagem_basico(self):
        scene = self._create_scene()
        person = self._create_person()
        result = self.editor.foto_colagem(scene, person,
                                           auto_remove_bg=False,
                                           color_match=False,
                                           edge_feather=0,
                                           shadow_intensity=0)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "foto_colagem")

    def test_foto_colagem_com_sombra(self):
        scene = self._create_scene()
        person = self._create_person()
        result = self.editor.foto_colagem(scene, person, auto_remove_bg=False)
        self.assertTrue(result.success)

    def test_foto_colagem_com_color_match(self):
        scene = self._create_scene()
        person = self._create_person()
        result = self.editor.foto_colagem(scene, person, auto_remove_bg=False,
                                           color_match=True, edge_feather=3)
        self.assertTrue(result.success)

    def test_foto_colagem_com_posicao(self):
        scene = self._create_scene((400, 300))
        person = self._create_person()
        result = self.editor.foto_colagem(scene, person, position=(50, 50),
                                           auto_remove_bg=False)
        self.assertTrue(result.success)

    def test_foto_colagem_com_reflexo(self):
        scene = self._create_scene((400, 400))
        person = self._create_person((60, 120))
        result = self.editor.foto_colagem(scene, person, auto_remove_bg=False,
                                           reflection=True)
        self.assertTrue(result.success)

    def test_foto_colagem_cena_invalida(self):
        result = self.editor.foto_colagem("/nonexistent.png", self._create_person())
        self.assertFalse(result.success)

    def test_foto_colagem_pessoa_invalida(self):
        result = self.editor.foto_colagem(self._create_scene(), "/nonexistent.png")
        self.assertFalse(result.success)

    def test_insert_person_backward_compat(self):
        scene = self._create_scene()
        person = self._create_person()
        result = self.editor.insert_person(scene, person, auto_remove_bg=False)
        self.assertTrue(result.success)

    def test_foto_colagem_escala_reduzida(self):
        scene = self._create_scene((400, 300))
        person = self._create_person((100, 200))
        result = self.editor.foto_colagem(scene, person, scale=0.5,
                                           auto_remove_bg=False)
        self.assertTrue(result.success)


class TestPhotoEditorBgReplacement(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self):
        img = Image.new("RGB", (100, 80), (200, 150, 100))
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def _create_bg_image(self):
        img = Image.new("RGB", (200, 160), (50, 100, 200))
        path = os.path.join(self.temp_dir, "bg.png")
        img.save(path)
        return path

    def test_trocar_fundo_com_cor(self):
        path = self._create_test_image()
        result = self.editor.trocar_fundo(path, background_color="#FF0000")
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "trocar_fundo")

    def test_trocar_fundo_com_imagem(self):
        path = self._create_test_image()
        bg = self._create_bg_image()
        result = self.editor.trocar_fundo(path, background_path=bg)
        self.assertTrue(result.success)

    def test_trocar_fundo_sem_fundo(self):
        path = self._create_test_image()
        result = self.editor.trocar_fundo(path)
        self.assertTrue(result.success)

    def test_trocar_fundo_com_blur(self):
        path = self._create_test_image()
        result = self.editor.trocar_fundo(path, background_color="#00FF00",
                                           blur_background=10)
        self.assertTrue(result.success)


class TestPhotoEditorBeauty(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_face_image(self):
        img = Image.new("RGB", (200, 200), (200, 150, 120))
        draw = ImageDraw.Draw(img)
        draw.ellipse([50, 50, 150, 150], fill=(220, 180, 140))
        draw.ellipse([80, 80, 95, 95], fill=(255, 255, 255))
        draw.ellipse([105, 80, 120, 95], fill=(255, 255, 255))
        path = os.path.join(self.temp_dir, "face.png")
        img.save(path)
        return path

    def test_retoque_beleza_skin_smooth(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, skin_smooth=0.5)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "retoque_beleza")

    def test_retoque_beleza_teeth_whiten(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, teeth_whiten=0.3)
        self.assertTrue(result.success)

    def test_retoque_beleza_red_eye(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, red_eye=True)
        self.assertTrue(result.success)

    def test_retoque_beleza_blemish(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, blemish=True)
        self.assertTrue(result.success)

    def test_retoque_beleza_skin_tone(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, skin_tone=0.3)
        self.assertTrue(result.success)

    def test_retoque_beleza_completo(self):
        path = self._create_face_image()
        result = self.editor.retoque_beleza(path, skin_smooth=0.5,
                                             teeth_whiten=0.3,
                                             red_eye=True, blemish=True,
                                             skin_tone=0.2,
                                             brightness_boost=0.1)
        self.assertTrue(result.success)

    def test_retoque_beleza_imagem_invalida(self):
        result = self.editor.retoque_beleza("/nonexistent.png")
        self.assertFalse(result.success)


class TestPhotoEditorSelectiveColor(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_colorful_image(self):
        img = Image.new("RGB", (100, 80), (255, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 20, 70, 60], fill=(0, 255, 0))
        path = os.path.join(self.temp_dir, "colorful.png")
        img.save(path)
        return path

    def test_cor_seletiva_keep_red(self):
        path = self._create_colorful_image()
        result = self.editor.cor_seletiva(path, target_color="red")
        self.assertTrue(result.success)

    def test_cor_seletiva_keep_blue(self):
        path = self._create_colorful_image()
        result = self.editor.cor_seletiva(path, target_color="blue")
        self.assertTrue(result.success)

    def test_cor_seletiva_remove_red(self):
        path = self._create_colorful_image()
        result = self.editor.cor_seletiva(path, target_color="red", keep_only=False)
        self.assertTrue(result.success)

    def test_cor_seletiva_invalid_color(self):
        path = self._create_colorful_image()
        result = self.editor.cor_seletiva(path, target_color="nonexistent")
        self.assertFalse(result.success)


class TestPhotoEditorLensBlur(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self):
        img = Image.new("RGB", (200, 150), (100, 150, 200))
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def test_desfoque_lente_gaussian(self):
        path = self._create_test_image()
        result = self.editor.desfoque_lente(path, blur_strength=10,
                                             blur_type="gaussian")
        self.assertTrue(result.success)

    def test_desfoque_lente_lens(self):
        path = self._create_test_image()
        result = self.editor.desfoque_lente(path, blur_strength=15,
                                             blur_type="lens")
        self.assertTrue(result.success)

    def test_desfoque_lente_com_vinheta(self):
        path = self._create_test_image()
        result = self.editor.desfoque_lente(path, blur_strength=10,
                                             vignette=True)
        self.assertTrue(result.success)

    def test_desfoque_lente_sem_vinheta(self):
        path = self._create_test_image()
        result = self.editor.desfoque_lente(path, blur_strength=10,
                                             vignette=False)
        self.assertTrue(result.success)

    def test_desfoque_lente_invalid_type(self):
        path = self._create_test_image()
        result = self.editor.desfoque_lente(path, blur_type="invalid")
        self.assertFalse(result.success)


class TestPhotoEditorDoubleExposure(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self, color=(100, 150, 200)):
        img = Image.new("RGB", (100, 80), color)
        path = os.path.join(self.temp_dir, f"test_{color[0]}.png")
        img.save(path)
        return path

    def test_dupla_exposicao_screen(self):
        base = self._create_test_image((100, 150, 200))
        overlay = self._create_test_image((200, 100, 50))
        result = self.editor.dupla_exposicao(base, overlay, blend_mode="screen")
        self.assertTrue(result.success)

    def test_dupla_exposicao_multiply(self):
        base = self._create_test_image()
        overlay = self._create_test_image((200, 100, 50))
        result = self.editor.dupla_exposicao(base, overlay, blend_mode="multiply")
        self.assertTrue(result.success)

    def test_dupla_exposicao_overlay(self):
        base = self._create_test_image()
        overlay = self._create_test_image((200, 100, 50))
        result = self.editor.dupla_exposicao(base, overlay, blend_mode="overlay")
        self.assertTrue(result.success)

    def test_dupla_exposicao_difference(self):
        base = self._create_test_image()
        overlay = self._create_test_image((200, 100, 50))
        result = self.editor.dupla_exposicao(base, overlay, blend_mode="difference")
        self.assertTrue(result.success)

    def test_dupla_exposicao_opacity(self):
        base = self._create_test_image()
        overlay = self._create_test_image()
        result = self.editor.dupla_exposicao(base, overlay, opacity=0.3)
        self.assertTrue(result.success)

    def test_dupla_exposicao_base_invalida(self):
        result = self.editor.dupla_exposicao("/nonexistent.png", self._create_test_image())
        self.assertFalse(result.success)


class TestPhotoEditorColorGrading(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self):
        img = Image.new("RGB", (100, 80), (128, 128, 128))
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def _test_grade(self, preset):
        path = self._create_test_image()
        return self.editor.gradacao_cor(path, preset=preset)

    def test_gradacao_cor_enhanced(self):
        result = self._test_grade("enhanced")
        self.assertTrue(result.success)

    def test_gradacao_cor_blockbuster(self):
        result = self._test_grade("blockbuster")
        self.assertTrue(result.success)

    def test_gradacao_cor_moody(self):
        result = self._test_grade("moody")
        self.assertTrue(result.success)

    def test_gradacao_cor_teal_orange(self):
        result = self._test_grade("teal_orange")
        self.assertTrue(result.success)

    def test_gradacao_cor_warm_golden(self):
        result = self._test_grade("warm_golden")
        self.assertTrue(result.success)

    def test_gradacao_cor_cold_blue(self):
        result = self._test_grade("cold_blue")
        self.assertTrue(result.success)

    def test_gradacao_cor_pastel(self):
        result = self._test_grade("pastel")
        self.assertTrue(result.success)

    def test_gradacao_cor_vibrant(self):
        result = self._test_grade("vibrant")
        self.assertTrue(result.success)

    def test_gradacao_cor_film_stock(self):
        result = self._test_grade("film_stock")
        self.assertTrue(result.success)

    def test_gradacao_cor_bleach_bypass(self):
        result = self._test_grade("bleach_bypass")
        self.assertTrue(result.success)

    def test_gradacao_cor_com_split_tone(self):
        path = self._create_test_image()
        result = self.editor.gradacao_cor(path, preset="enhanced",
                                           shadow_tint="blue",
                                           highlight_tint="orange")
        self.assertTrue(result.success)

    def test_gradacao_cor_com_saturation(self):
        path = self._create_test_image()
        result = self.editor.gradacao_cor(path, preset="enhanced",
                                           saturation_shift=0.3)
        self.assertTrue(result.success)


class TestPhotoEditorStyleTransfer(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self, color=(100, 150, 200)):
        img = Image.new("RGB", (100, 80), color)
        path = os.path.join(self.temp_dir, f"test_{color[0]}.png")
        img.save(path)
        return path

    def test_transferencia_estilo_basico(self):
        content = self._create_test_image((100, 150, 200))
        style = self._create_test_image((200, 100, 50))
        result = self.editor.transferencia_estilo(content, style, strength=0.5)
        self.assertTrue(result.success)

    def test_transferencia_estilo_preserve_color(self):
        content = self._create_test_image()
        style = self._create_test_image((200, 100, 50))
        result = self.editor.transferencia_estilo(content, style,
                                                   strength=0.7,
                                                   preserve_color=True)
        self.assertTrue(result.success)

    def test_transferencia_estilo_strength_zero(self):
        content = self._create_test_image()
        style = self._create_test_image()
        result = self.editor.transferencia_estilo(content, style, strength=0.0)
        self.assertTrue(result.success)

    def test_transferencia_estilo_content_invalida(self):
        result = self.editor.transferencia_estilo("/nonexistent.png",
                                                   self._create_test_image())
        self.assertFalse(result.success)

    def test_transferencia_estilo_style_invalida(self):
        result = self.editor.transferencia_estilo(self._create_test_image(),
                                                   "/nonexistent.png")
        self.assertFalse(result.success)


class TestPhotoEditorPerspective(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self):
        img = Image.new("RGB", (200, 150), (100, 150, 200))
        draw = ImageDraw.Draw(img)
        draw.line([(50, 20), (150, 130)], fill=(255, 255, 255), width=3)
        draw.line([(20, 100), (180, 50)], fill=(200, 200, 200), width=3)
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def test_corrigir_perspectiva_auto(self):
        path = self._create_test_image()
        result = self.editor.corrigir_perspectiva(path, correction_type="auto")
        self.assertTrue(result.success)

    def test_corrigir_perspectiva_vertical(self):
        path = self._create_test_image()
        result = self.editor.corrigir_perspectiva(path, correction_type="vertical")
        self.assertTrue(result.success)

    def test_corrigir_perspectiva_horizontal(self):
        path = self._create_test_image()
        result = self.editor.corrigir_perspectiva(path, correction_type="horizontal")
        self.assertTrue(result.success)

    def test_corrigir_perspectiva_manual(self):
        path = self._create_test_image()
        h, w = 150, 200
        src = [(10, 10), (190, 20), (180, 140), (20, 130)]
        dst = [(0, 0), (200, 0), (200, 150), (0, 150)]
        result = self.editor.corrigir_perspectiva(path, correction_type="manual",
                                                   src_points=src,
                                                   dst_points=dst)
        self.assertTrue(result.success)

    def test_corrigir_perspectiva_imagem_invalida(self):
        result = self.editor.corrigir_perspectiva("/nonexistent.png")
        self.assertFalse(result.success)


class TestPhotoEditorGetStatus(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()

    def test_status_includes_new_operations(self):
        status = self.editor.get_status()
        self.assertIn("capabilities", status)

    def test_collage_templates_exist(self):
        self.assertIn("2x2", self.editor.COLLAGE_TEMPLATES)
        self.assertIn("3x3", self.editor.COLLAGE_TEMPLATES)
        self.assertIn("4x4", self.editor.COLLAGE_TEMPLATES)
        self.assertIn("big_left", self.editor.COLLAGE_TEMPLATES)

    def test_preset_luts_exist(self):
        self.assertIn("blockbuster", self.editor.PRESET_LUTS)
        self.assertIn("teal_orange", self.editor.PRESET_LUTS)
        self.assertIn("enhanced", self.editor.PRESET_LUTS)
        self.assertIn("moody", self.editor.PRESET_LUTS)

    def test_hex_to_rgb(self):
        rgb = self.editor._hex_to_rgb("#FF0000")
        self.assertEqual(rgb, (255, 0, 0))

    def test_hex_to_rgb_white(self):
        rgb = self.editor._hex_to_rgb("#FFFFFF")
        self.assertEqual(rgb, (255, 255, 255))


if __name__ == "__main__":
    import time
    unittest.main()
