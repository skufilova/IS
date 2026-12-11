
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Linq;

using AForge.Imaging;
using AForge.Imaging.Filters;

namespace AIMLTGBot
{
    public static class NeuralNetworkService
    {
        // 1. НАСТРОЙКИ ОБРАБОТКИ ИЗОБРАЖЕНИЯ


        // Количество входных сенсоров нейронной сети.
        public const int Inputs = 13;

        // Максимальное количество компонентов.
        private const int MaxComponents = 5;

        // Минимальные размеры компонента.
        private const int MinWidth = 3;

        private const int MinHeight = 3;

        private const int MinArea = 16;

        // Минимальное расстояние до границ кадра.
        private const int BorderMargin = 3;


        // 2. ОБРАБОТКА ИЗОБРАЖЕНИЯ

        // Перегрузка с двумя аргументами.
        // Сохраняется для совместимости со старым кодом.
        public static double[] Process(
            Bitmap source,
            out Bitmap preview)
        {
            int componentCount;

            return Process(
                source,
                out preview,
                out componentCount
            );
        }

        // Основной метод обработки с тремя аргументами.
        public static double[] Process(
            Bitmap source,
            out Bitmap preview,
            out int componentCount)
        {
            preview = null;

            componentCount = 0;

            if (source == null)
            {
                return null;
            }

            var imageBounds = new Rectangle(
                0,
                0,
                source.Width,
                source.Height
            );

            // Приводим изображение к формату RGB.
            using (Bitmap rgb = source.Clone(
                imageBounds,
                PixelFormat.Format24bppRgb))
            {
                // Преобразуем изображение в оттенки серого.
                using (Bitmap gray =
                    Grayscale.CommonAlgorithms.BT709.Apply(rgb))
                {
                    // Бинаризация изображения.
                    Binarize(gray);

                    // Поиск связанных компонентов.
                    Rectangle[] components =
                        FindComponents(gray);

                    // Возвращаем фактическое количество
                    // обнаруженных компонентов.
                    componentCount = components.Length;

                    // Создаём изображение для интерфейса.
                    preview = CreatePreview(
                        gray,
                        components
                    );

                    // Проверяем количество компонентов.
                    if (componentCount == 0 ||
                        componentCount > MaxComponents)
                    {
                        return null;
                    }

                    // Определяем общие границы образа.
                    Rectangle bounds = components.Aggregate(
                        Rectangle.Union
                    );

                    // Проверяем размеры образа.
                    if (bounds.Width > gray.Width * 0.98 ||
                        bounds.Height > gray.Height * 0.98)
                    {
                        return null;
                    }

                    // Вычисляем 13 входных признаков.
                    return ExtractFeatures(
                        gray,
                        components,
                        bounds
                    );
                }
            }
        }


        // ====================================================
        // 3. БИНАРИЗАЦИЯ ИЗОБРАЖЕНИЯ
        // ====================================================

        private static void Binarize(Bitmap image)
        {
            // Медианный фильтр удаляет мелкие шумы.
            var median = new Median(3);

            median.ApplyInPlace(image);

            // Адаптивная бинаризация.
            // Учитывает локальную яркость изображения.
            var threshold = new BradleyLocalThresholding
            {
                WindowSize = 41,

                PixelBrightnessDifferenceLimit = 0.10f
            };

            threshold.ApplyInPlace(image);

            // Инвертируем изображение:
            // фон становится чёрным,
            // рукописный символ становится белым.
            var invert = new Invert();

            invert.ApplyInPlace(image);

            // Морфологическое замыкание.
            // Соединяет небольшие разрывы внутри линий.
            var closing = new Closing(
                new short[,]
                {
                    { 1, 1, 1, 1, 1 },
                    { 1, 1, 1, 1, 1 },
                    { 1, 1, 1, 1, 1 },
                    { 1, 1, 1, 1, 1 },
                    { 1, 1, 1, 1, 1 }
                }
            );

            closing.ApplyInPlace(image);
        }


        // ====================================================
        // 4. ПОИСК СВЯЗНЫХ КОМПОНЕНТОВ
        // ====================================================

        private static Rectangle[] FindComponents(
            Bitmap image)
        {
            // BlobCounter обнаруживает группы
            // связанных белых пикселей.
            var blobCounter = new BlobCounter
            {
                FilterBlobs = true,

                MinWidth = MinWidth,

                MinHeight = MinHeight
            };

            blobCounter.ProcessImage(image);

            Rectangle[] rectangles =
                blobCounter.GetObjectsRectangles();

            Rectangle[] components = rectangles

                // Исключаем слишком мелкие области.
                .Where(rectangle =>
                    rectangle.Width *
                    rectangle.Height >= MinArea)

                // Исключаем объекты на границах кадра.
                .Where(rectangle =>
                    rectangle.Left > BorderMargin &&

                    rectangle.Top > BorderMargin &&

                    rectangle.Right <
                        image.Width - BorderMargin &&

                    rectangle.Bottom <
                        image.Height - BorderMargin)

                // Исключаем длинные вертикальные полосы.
                // Например, случайно попавший край бумаги.
                .Where(rectangle =>
                    rectangle.Height <= rectangle.Width * 3)

                // Сортируем точки и тире слева направо.
                .OrderBy(rectangle => rectangle.Left)

                .ToArray();

            return components;
        }


        // 5. ВИЗУАЛИЗАЦИЯ КОМПОНЕНТОВ

        private static Bitmap CreatePreview(
            Bitmap binary,
            Rectangle[] components)
        {
            // Создаём цветное изображение,
            // чтобы нарисовать зелёные прямоугольники.
            var preview = new Bitmap(
                binary.Width,
                binary.Height,
                PixelFormat.Format24bppRgb
            );

            using (var graphics = Graphics.FromImage(preview))
            {
                graphics.DrawImageUnscaled(
                    binary,
                    0,
                    0
                );

                using (var pen = new Pen(Color.LimeGreen, 2))

                using (var font = new Font("Arial", 10))

                using (var brush = new SolidBrush(Color.Yellow))
                {
                    for (int i = 0; i < components.Length; i++)
                    {
                        Rectangle rectangle = components[i];

                        // Выделяем найденный компонент.
                        graphics.DrawRectangle(
                            pen,
                            rectangle
                        );

                        // Выводим его порядковый номер.
                        graphics.DrawString(
                            (i + 1).ToString(),
                            font,
                            brush,
                            rectangle.Left,
                            Math.Max(0, rectangle.Top - 16)
                        );
                    }
                }
            }

            return preview;
        }



        // 6. ИЗВЛЕЧЕНИЕ 13 ВХОДНЫХ ПРИЗНАКОВ

        private static double[] ExtractFeatures(
            Bitmap image,
            Rectangle[] components,
            Rectangle bounds)
        {
            // Все сенсоры первоначально равны нулю.
            var features = new double[Inputs];

            // Находим самый широкий компонент.
            double maxWidth = components.Max(
                rectangle => rectangle.Width
            );


            // ------------------------------------------------
            // Сенсоры 1-5:
            // относительная ширина компонентов.
            // ------------------------------------------------

            for (int i = 0; i < components.Length; i++)
            {
                features[i] =
                    components[i].Width / maxWidth;
            }


            // ------------------------------------------------
            // Сенсоры 6-10:
            // пропорции отдельных компонентов.
            // ------------------------------------------------

            for (int i = 0; i < components.Length; i++)
            {
                double width = components[i].Width;

                double height = components[i].Height;

                features[5 + i] =
                    width / (width + height);
            }


            // ------------------------------------------------
            // Сенсор 11:
            // нормализованное количество компонентов.
            // ------------------------------------------------

            features[10] =
                (double)components.Length /
                MaxComponents;


            // ------------------------------------------------
            // Сенсор 12:
            // общие пропорции рукописного образа.
            // ------------------------------------------------

            features[11] =
                (double)bounds.Width /
                (bounds.Width + bounds.Height);


            // ------------------------------------------------
            // Сенсор 13:
            // доля закрашенных пикселей.
            // ------------------------------------------------

            features[12] = CalculateInkDensity(
                image,
                components,
                bounds
            );

            return features;
        }



        // 7. РАСЧЁТ ПЛОТНОСТИ ЗАКРАШИВАНИЯ


        private static double CalculateInkDensity(
            Bitmap image,
            Rectangle[] components,
            Rectangle bounds)
        {
            int inkPixels = 0;

            // Перебираем пиксели внутри принятых
            // ограничивающих прямоугольников.
            foreach (Rectangle rectangle in components)
            {
                for (
                    int y = rectangle.Top;
                    y < rectangle.Bottom;
                    y++)
                {
                    for (
                        int x = rectangle.Left;
                        x < rectangle.Right;
                        x++)
                    {
                        Color pixel = image.GetPixel(x, y);

                        // Белый пиксель соответствует
                        // чернилам на бумаге.
                        if (pixel.R > 127)
                        {
                            inkPixels++;
                        }
                    }
                }
            }

            int totalPixels =
                bounds.Width * bounds.Height;

            if (totalPixels == 0)
            {
                return 0;
            }

            double density =
                (double)inkPixels / totalPixels;

            // Защита от двойного подсчёта пикселей
            // при пересечении прямоугольников.
            return Math.Min(1.0, density);
        }
    }
}
