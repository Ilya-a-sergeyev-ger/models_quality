"""
Скрипт для оценки сравнительного качества моделей.
Критерий качества: образцы из одной папки должны быть похожи между собой (высокое косинусное сходство),
а образцы из разных папок должны отличаться (низкое косинусное сходство).
"""

import os
import numpy as np
from pathlib import Path
from itertools import combinations
from typing import Dict, List, Tuple


def generate_vectors(folder_path: str) -> np.ndarray:
    """
    Фиктивная функция для генерации векторов-эмбеддингов из папки с образцами.

    Args:
        folder_path: Путь к папке с образцами

    Returns:
        np.ndarray: Массив векторов размерности (N, embedding_dim)
    """
    # TODO: Реализовать реальную генерацию эмбеддингов
    pass


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Вычисляет косинусное сходство между двумя векторами.
    """
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(vec1, vec2) / (norm1 * norm2)


def compute_intra_class_similarity(vectors: np.ndarray) -> float:
    """
    Вычисляет среднее косинусное сходство внутри класса (между всеми парами векторов).

    Args:
        vectors: Массив векторов одного класса (N, embedding_dim)

    Returns:
        Среднее косинусное сходство
    """
    if vectors is None or len(vectors) < 2:
        return 0.0

    similarities = []
    for i, j in combinations(range(len(vectors)), 2):
        sim = cosine_similarity(vectors[i], vectors[j])
        similarities.append(sim)

    return np.mean(similarities) if similarities else 0.0


def compute_inter_class_similarity(vectors1: np.ndarray, vectors2: np.ndarray) -> float:
    """
    Вычисляет среднее косинусное сходство между двумя классами.

    Args:
        vectors1: Массив векторов первого класса
        vectors2: Массив векторов второго класса

    Returns:
        Среднее косинусное сходство между классами
    """
    if vectors1 is None or vectors2 is None or len(vectors1) == 0 or len(vectors2) == 0:
        return 0.0

    similarities = []
    for v1 in vectors1:
        for v2 in vectors2:
            sim = cosine_similarity(v1, v2)
            similarities.append(sim)

    return np.mean(similarities) if similarities else 0.0


def evaluate_model(model_path: str, samples_root: str) -> Dict:
    """
    Оценивает качество модели на наборе образцов.

    Args:
        model_path: Путь к файлу модели (.pt)
        samples_root: Корневая папка с подпапками образцов

    Returns:
        Словарь с метриками качества
    """
    # Получаем список папок с образцами
    sample_folders = [
        os.path.join(samples_root, d)
        for d in os.listdir(samples_root)
        if os.path.isdir(os.path.join(samples_root, d))
    ]

    if len(sample_folders) < 2:
        raise ValueError("Необходимо минимум 2 папки с образцами для оценки")

    # TODO: Загрузить модель из model_path перед генерацией векторов
    # model = torch.load(model_path)

    # Генерируем эмбеддинги для каждой папки
    class_vectors: Dict[str, np.ndarray] = {}
    for folder in sample_folders:
        class_name = os.path.basename(folder)
        class_vectors[class_name] = generate_vectors(folder)

    # Вычисляем внутриклассовое сходство (intra-class similarity)
    intra_similarities = []
    for class_name, vectors in class_vectors.items():
        sim = compute_intra_class_similarity(vectors)
        intra_similarities.append(sim)

    avg_intra_similarity = np.mean(intra_similarities) if intra_similarities else 0.0

    # Вычисляем межклассовое сходство (inter-class similarity)
    inter_similarities = []
    class_names = list(class_vectors.keys())
    for i, j in combinations(range(len(class_names)), 2):
        sim = compute_inter_class_similarity(
            class_vectors[class_names[i]],
            class_vectors[class_names[j]]
        )
        inter_similarities.append(sim)

    avg_inter_similarity = np.mean(inter_similarities) if inter_similarities else 0.0

    # Качество модели: высокое внутриклассовое сходство и низкое межклассовое
    # Метрика: разница между средним внутриклассовым и межклассовым сходством
    quality_score = avg_intra_similarity - avg_inter_similarity

    return {
        "model_path": model_path,
        "avg_intra_class_similarity": avg_intra_similarity,
        "avg_inter_class_similarity": avg_inter_similarity,
        "quality_score": quality_score,
        "num_classes": len(class_vectors)
    }


def compare_models(models_folder: str, samples_root: str) -> List[Dict]:
    """
    Сравнивает качество всех моделей из папки.

    Args:
        models_folder: Папка с файлами моделей (.pt)
        samples_root: Корневая папка с подпапками образцов

    Returns:
        Список результатов оценки, отсортированный по качеству (лучшие первые)
    """
    # Находим все файлы моделей
    model_files = [
        os.path.join(models_folder, f)
        for f in os.listdir(models_folder)
        if f.endswith('.pt')
    ]

    if not model_files:
        raise ValueError(f"Не найдено файлов моделей (.pt) в папке {models_folder}")

    print(f"Найдено моделей: {len(model_files)}")
    print(f"Папки с образцами: {samples_root}")
    print("-" * 60)

    results = []
    for model_path in model_files:
        print(f"Оценка модели: {os.path.basename(model_path)}...")
        try:
            result = evaluate_model(model_path, samples_root)
            results.append(result)
        except Exception as e:
            print(f"  Ошибка: {e}")

    # Сортируем по качеству (лучшие первые)
    results.sort(key=lambda x: x["quality_score"], reverse=True)

    return results


def print_results(results: List[Dict]):
    """
    Выводит результаты сравнения моделей в удобном формате.
    """
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ МОДЕЛЕЙ")
    print("=" * 60)
    print(f"{'Место':<6}{'Модель':<30}{'Внутр.':<10}{'Межкл.':<10}{'Оценка':<10}")
    print("-" * 60)

    for i, result in enumerate(results, 1):
        model_name = os.path.basename(result["model_path"])
        print(f"{i:<6}{model_name:<30}"
              f"{result['avg_intra_class_similarity']:<10.4f}"
              f"{result['avg_inter_class_similarity']:<10.4f}"
              f"{result['quality_score']:<10.4f}")

    print("-" * 60)
    if results:
        best = results[0]
        print(f"\nЛучшая модель: {os.path.basename(best['model_path'])}")
        print(f"  Оценка качества: {best['quality_score']:.4f}")
        print(f"  Внутриклассовое сходство: {best['avg_intra_class_similarity']:.4f}")
        print(f"  Межклассовое сходство: {best['avg_inter_class_similarity']:.4f}")


def main():
    """
    Главная функция запуска скрипта.
    """
    # Пути к папкам (настроить под реальную структуру)
    models_folder = "./models"      # Папка с моделями .pt
    samples_root = "./samples"      # Папка с подпапками образцов

    # Проверка существования папок
    if not os.path.exists(models_folder):
        print(f"Ошибка: папка с моделями не найдена: {models_folder}")
        return

    if not os.path.exists(samples_root):
        print(f"Ошибка: папка с образцами не найдена: {samples_root}")
        return

    # Сравнение моделей
    results = compare_models(models_folder, samples_root)

    # Вывод результатов
    print_results(results)


if __name__ == "__main__":
    main()
