
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

using AForge.Video;
using AForge.Video.DirectShow;
using AForge.Neuro;
using AForge.Neuro.Learning;

namespace AIMLTGBot
{
    public class MainForm : Form
    {
        private static readonly string[] Names =
        {
            "Ш ----",
            "Н -.",
            "Г --.",
            "Е .",
            "П .--.",
            "Т -",
            "Ц -.-.",
            "З --..",
            "А .-",
            "Ь -..-"
        };

        private const int InputCount = NeuralNetworkService.Inputs;
        private const int HiddenCount = 24;
        private const int OutputCount = 10;

        private const int EpochCount = 1000;
        private const double LearningRate = 0.2;

        private const int MinSamples = 2;
        private const int AugmentationCount = 6;


         // 2. ЭЛЕМЕНТЫ ГРАФИЧЕСКОГО ИНТЕРФЕЙСА
 
        private readonly PictureBox camera = new PictureBox();
        private readonly PictureBox processed = new PictureBox();

        private readonly ComboBox devices = new ComboBox();
        private readonly ComboBox classes = new ComboBox();

        private readonly TextBox report = new TextBox();

        private readonly Label status = new Label();
        private readonly Label imageStatus = new Label();

        private readonly Button start = new Button();
        private readonly Button save = new Button();
        private readonly Button train = new Button();
        private readonly Button recognize = new Button();



        // 3. ПЕРЕМЕННЫЕ ПРОГРАММЫ
        // Папка с обучающими изображениями.
        private readonly string root = Path.Combine(
            AppDomain.CurrentDomain.BaseDirectory,
            "dataset"
        );

        // Объект для синхронизации доступа к камере.
        private readonly object sync = new object();

        private Bitmap latest;

        private VideoCaptureDevice video;
        private FilterInfoCollection list;

        // Самописная нейронная сеть.
        private StudentNetwork custom;

        // Библиотечная нейронная сеть.
        private ActivationNetwork library;

        // Выполняется ли обучение.
        private bool busy;

        // Таймер обновления изображения камеры.
        private readonly Timer timer = new Timer
        {
            Interval = 180
        };

        // Один элемент обучающей выборки.
        private class Item
        {
            public double[] X;
            public int Y;
        }



        // 4. КОНСТРУКТОР ГЛАВНОГО ОКНА
        public MainForm()
        {
            Text = "Распознавание азбуки Морзе";

            Width = 1100;
            Height = 820;

            MinimumSize = new Size(1000, 700);

            StartPosition = FormStartPosition.CenterScreen;

            InitializeInterface();
            CreateDatasetFolders();
            FindCameras();

            // Обработчики кнопок.
            start.Click += (s, e) => ToggleCamera();

            save.Click += (s, e) => Save();

            train.Click += async (s, e) => await Train();

            recognize.Click += (s, e) => Recognize();

            // Обновление изображения.
            timer.Tick += (s, e) => Preview();

            timer.Start();

            // Закрытие приложения.
            FormClosing += (s, e) =>
            {
                if (busy)
                {
                    e.Cancel = true;

                    MessageBox.Show(
                        "Дождитесь завершения обучения"
                    );

                    return;
                }

                timer.Stop();

                StopCamera();

                timer.Dispose();
            };

            Counts();
        }



        // 5. СОЗДАНИЕ ГРАФИЧЕСКОГО ИНТЕРФЕЙСА
        private void InitializeInterface()
        {
            var top = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                Height = 105,
                AutoSize = false
            };

            devices.Width = 210;

            devices.DropDownStyle =
                ComboBoxStyle.DropDownList;

            classes.Width = 125;

            classes.DropDownStyle =
                ComboBoxStyle.DropDownList;

            classes.Items.AddRange(Names);

            classes.SelectedIndex = 0;

            start.Text = "Включить камеру";
            save.Text = "Сохранить";
            train.Text = "Обучить";
            recognize.Text = "Распознать";

            start.Width = 145;
            save.Width = 105;
            train.Width = 105;
            recognize.Width = 120;

            top.Controls.AddRange(new Control[]
            {
                devices,
                start,
                classes,
                save,
                train,
                recognize
            });

            // Строка количества сохранённых образов.
            status.Width = 1000;
            status.Height = 25;

            status.Font = new Font(
                "Segoe UI",
                10,
                FontStyle.Bold
            );

            top.Controls.Add(status);

            // Информация о текущем изображении.
            imageStatus.Width = 1000;
            imageStatus.Height = 25;

            imageStatus.Text = "Камера выключена";

            top.Controls.Add(imageStatus);


            // Панель с изображениями.
            var images = new TableLayoutPanel
            {
                Dock = DockStyle.Top,
                Height = 300,
                ColumnCount = 2,
                RowCount = 2
            };

            images.ColumnStyles.Add(
                new ColumnStyle(SizeType.Percent, 50)
            );

            images.ColumnStyles.Add(
                new ColumnStyle(SizeType.Percent, 50)
            );

            images.RowStyles.Add(
                new RowStyle(SizeType.Absolute, 25)
            );

            images.RowStyles.Add(
                new RowStyle(SizeType.Percent, 100)
            );

            var cameraTitle = new Label
            {
                Text = "Исходное изображение",
                Dock = DockStyle.Fill,

                TextAlign =
                    ContentAlignment.MiddleCenter
            };

            var processedTitle = new Label
            {
                Text = "Обработанное изображение",
                Dock = DockStyle.Fill,

                TextAlign =
                    ContentAlignment.MiddleCenter
            };

            images.Controls.Add(cameraTitle, 0, 0);

            images.Controls.Add(processedTitle, 1, 0);

            foreach (var picture in new[]
            {
                camera,
                processed
            })
            {
                picture.Dock = DockStyle.Fill;

                picture.SizeMode =
                    PictureBoxSizeMode.Zoom;

                picture.BackColor = Color.White;

                picture.BorderStyle =
                    BorderStyle.FixedSingle;
            }

            images.Controls.Add(camera, 0, 1);

            images.Controls.Add(processed, 1, 1);


            // Текстовое поле результатов.
            report.Multiline = true;
            report.ReadOnly = true;

            report.ScrollBars = ScrollBars.Vertical;

            report.Dock = DockStyle.Fill;

            report.Font = new Font("Consolas", 11);

            // Добавляем элементы на форму.
            Controls.Add(report);
            Controls.Add(images);
            Controls.Add(top);
        }


        // 6. РАБОТА С ОБУЧАЮЩЕЙ ВЫБОРКОЙ
        private void CreateDatasetFolders()
        {
            for (int i = 0; i < OutputCount; i++)
            {
                string folder = Path.Combine(
                    root,
                    i.ToString()
                );

                Directory.CreateDirectory(folder);
            }
        }

        // Отображение количества сохранённых образов.
        private void Counts()
        {
            var counts = new List<string>();

            for (int i = 0; i < OutputCount; i++)
            {
                string folder = Path.Combine(
                    root,
                    i.ToString()
                );

                int count = Directory.GetFiles(
                    folder,
                    "*.png"
                ).Length;

                string letter = Names[i].Split(' ')[0];

                counts.Add(letter + ":" + count);
            }

            status.Text =
                "Оригиналы: " + string.Join(" | ", counts);
        }


        // 7. ПОИСК И УПРАВЛЕНИЕ КАМЕРОЙ
        private void FindCameras()
        {
            list = new FilterInfoCollection(
                FilterCategory.VideoInputDevice
            );

            foreach (FilterInfo device in list)
            {
                devices.Items.Add(device.Name);
            }

            if (devices.Items.Count > 0)
            {
                devices.SelectedIndex = 0;
            }
        }

        // Включение или выключение камеры.
        private void ToggleCamera()
        {
            if (video != null && video.IsRunning)
            {
                StopCamera();
            }
            else
            {
                StartCamera();
            }
        }

        // Запуск выбранной камеры.
        private void StartCamera()
        {
            StopCamera();

            if (devices.SelectedIndex < 0)
            {
                MessageBox.Show("Камера не найдена");
                return;
            }

            try
            {
                video = new VideoCaptureDevice(
                    list[devices.SelectedIndex].MonikerString
                );

                video.NewFrame += CameraNewFrame;

                video.VideoSourceError += (s, e) =>
                {
                    if (IsDisposed || !IsHandleCreated)
                    {
                        return;
                    }

                    BeginInvoke(new Action(() =>
                    {
                        imageStatus.Text =
                            "Ошибка камеры: " + e.Description;

                        imageStatus.ForeColor = Color.DarkRed;
                    }));
                };

                video.Start();

                start.Text = "Выключить камеру";

                imageStatus.Text = "Камера включена";

                imageStatus.ForeColor = Color.DarkGreen;
            }
            catch (Exception exception)
            {
                StopCamera();

                MessageBox.Show(
                    "Ошибка запуска камеры:\n" +
                    exception.Message
                );
            }
        }

        // Получение нового кадра.
        private void CameraNewFrame(
            object sender,
            NewFrameEventArgs e)
        {
            lock (sync)
            {
                latest?.Dispose();

                latest = (Bitmap)e.Frame.Clone();
            }
        }

        // Остановка камеры.
        private void StopCamera()
        {
            if (video != null)
            {
                video.NewFrame -= CameraNewFrame;

                if (video.IsRunning)
                {
                    video.SignalToStop();

                    video.WaitForStop();
                }

                video = null;
            }

            lock (sync)
            {
                latest?.Dispose();

                latest = null;
            }

            SetImage(camera, null);

            SetImage(processed, null);

            start.Text = "Включить камеру";

            imageStatus.Text = "Камера выключена";

            imageStatus.ForeColor = Color.Black;
        }



        // 8. ПОЛУЧЕНИЕ И ОТОБРАЖЕНИЕ КАДРА
        private Bitmap Frame()
        {
            lock (sync)
            {
                if (latest == null)
                {
                    return null;
                }

                // Используем центральную область кадра.
                int width = latest.Width * 3 / 4;

                int height = latest.Height / 2;

                int x = (latest.Width - width) / 2;

                int y = (latest.Height - height) / 2;

                var rectangle = new Rectangle(
                    x,
                    y,
                    width,
                    height
                );

                return latest.Clone(
                    rectangle,
                    PixelFormat.Format24bppRgb
                );
            }
        }

        // Замена изображения с освобождением памяти.
        private void SetImage(
            PictureBox picture,
            Bitmap bitmap)
        {
            var oldImage = picture.Image;

            picture.Image = bitmap;

            oldImage?.Dispose();
        }

        // Отображение текущего кадра.
        private void Preview()
        {
            using (Bitmap frame = Frame())
            {
                if (frame == null)
                {
                    return;
                }

                SetImage(camera, (Bitmap)frame.Clone());

                Bitmap processedImage;
                int componentCount;

                double[] features =
                    NeuralNetworkService.Process(
                        frame,
                        out processedImage,
                        out componentCount
                    );

                SetImage(processed, processedImage);

                if (features == null)
                {
                    imageStatus.ForeColor = Color.DarkRed;

                    imageStatus.Text =
                        "Найдено компонентов: " +
                        componentCount +
                        ". Некорректный образ";
                }
                else
                {
                    imageStatus.ForeColor = Color.DarkGreen;

                    imageStatus.Text =
                        "Найдено компонентов: " +
                        componentCount +
                        ". Образ готов к обработке";
                }
            }
        }



        // 9. СОХРАНЕНИЕ ОБУЧАЮЩЕГО ОБРАЗА
        private void Save()
        {
            using (Bitmap frame = Frame())
            {
                if (frame == null)
                {
                    MessageBox.Show(
                        "Сначала включите камеру"
                    );

                    return;
                }

                Bitmap processedImage;
                int componentCount;

                double[] features =
                    NeuralNetworkService.Process(
                        frame,
                        out processedImage,
                        out componentCount
                    );

                processedImage?.Dispose();

                if (features == null)
                {
                    MessageBox.Show(
                        "Некорректное изображение.\n" +
                        "Найдено компонентов: " +
                        componentCount
                    );

                    return;
                }

                // Получаем код выбранной буквы.
                string morseCode =
                    Names[classes.SelectedIndex].Split(' ')[1];

                int expectedCount = morseCode.Length;

                // Проверяем количество точек и тире.
                if (componentCount != expectedCount)
                {
                    MessageBox.Show(
                        "Неправильное количество компонентов.\n" +
                        "Ожидается: " + expectedCount +
                        "\nОбнаружено: " + componentCount
                    );

                    return;
                }

                string filename =
                    Guid.NewGuid().ToString() + ".png";

                string path = Path.Combine(
                    root,
                    classes.SelectedIndex.ToString(),
                    filename
                );

                // Сохраняем исходное изображение.
                frame.Save(path, ImageFormat.Png);
            }

            Counts();
        }



        // 10. ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
        // Номер нейрона с максимальным выходным значением.
        private static int Arg(double[] values)
        {
            return Array.IndexOf(
                values,
                values.Max()
            );
        }

        // Формирование правильного ответа.
        private static double[] Target(int classIndex)
        {
            double[] target = new double[OutputCount];

            target[classIndex] = 1.0;

            return target;
        }

        // Среднеквадратичная ошибка.
        private static double MeanSquaredError(
            double[] output,
            double[] target)
        {
            double sum = 0;

            for (int i = 0; i < output.Length; i++)
            {
                double difference =
                    output[i] - target[i];

                sum += difference * difference;
            }

            return sum / output.Length;
        }

        // Случайное перемешивание выборки.
        private static void Shuffle<T>(
            List<T> samples,
            Random random)
        {
            for (int i = samples.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);

                T temp = samples[i];

                samples[i] = samples[j];

                samples[j] = temp;
            }
        }


        // 11. ИСКУССТВЕННОЕ УВЕЛИЧЕНИЕ ВЫБОРКИ


        private static Bitmap Augment(
            Bitmap original,
            Random random)
        {
            var bitmap = new Bitmap(
                original.Width,
                original.Height
            );

            using (var graphics = Graphics.FromImage(bitmap))
            {
                graphics.Clear(Color.White);

                graphics.TranslateTransform(
                    bitmap.Width / 2f,
                    bitmap.Height / 2f
                );

                // Случайный поворот от -4 до +4 градусов.
                float angle = (float)(
                    random.NextDouble() * 8 - 4
                );

                graphics.RotateTransform(angle);

                // Случайное изменение пропорций.
                float scaleX = (float)(
                    0.9 + random.NextDouble() * 0.2
                );

                float scaleY = (float)(
                    0.9 + random.NextDouble() * 0.2
                );

                graphics.ScaleTransform(scaleX, scaleY);

                graphics.DrawImage(
                    original,
                    -bitmap.Width / 2f,
                    -bitmap.Height / 2f,
                    original.Width,
                    original.Height
                );
            }

            return bitmap;
        }

        // Создание элемента выборки.
        private static Item CreateItem(
            Bitmap bitmap,
            int classIndex)
        {
            Bitmap processedImage;
            int componentCount;

            double[] features =
                NeuralNetworkService.Process(
                    bitmap,
                    out processedImage,
                    out componentCount
                );

            processedImage?.Dispose();

            int expectedCount =
                Names[classIndex].Split(' ')[1].Length;

            // Исключаем некорректные изображения.
            if (features == null ||
                componentCount != expectedCount)
            {
                return null;
            }

            return new Item
            {
                X = features,

                Y = classIndex
            };
        }



        // 12. ПОДГОТОВКА ВЫБОРКИ

        private void PrepareDataset(
            List<Item> trainingSamples,
            List<Item> testingSamples,
            Random random)
        {
            for (int y = 0; y < OutputCount; y++)
            {
                string folder = Path.Combine(
                    root,
                    y.ToString()
                );

                var paths = Directory
                    .GetFiles(folder, "*.png")
                    .OrderBy(path => path)
                    .ToList();

                Shuffle(paths, random);

                var validPaths = new List<string>();

                // Проверяем сохранённые оригиналы.
                foreach (string path in paths)
                {
                    using (var bitmap = new Bitmap(path))
                    {
                        Item item = CreateItem(bitmap, y);

                        if (item != null)
                        {
                            validPaths.Add(path);
                        }
                    }
                }

                if (validPaths.Count < MinSamples)
                {
                    throw new Exception(
                        "Недостаточно корректных оригиналов: " +
                        Names[y] +
                        "\r\nНайдено корректных: " +
                        validPaths.Count +
                        "\r\nВсего файлов: " +
                        paths.Count +
                        "\r\nТребуется минимум: " +
                        MinSamples
                    );
                }

                // 20% оригиналов используем для тестирования.
                int testCount = Math.Max(
                    1,
                    validPaths.Count / 5
                );

                for (int i = 0; i < validPaths.Count; i++)
                {
                    using (
                        var bitmap = new Bitmap(validPaths[i])
                    )
                    {
                        Item original = CreateItem(bitmap, y);

                        if (original == null)
                        {
                            continue;
                        }

                        if (i < testCount)
                        {
                            testingSamples.Add(original);
                        }
                        else
                        {
                            trainingSamples.Add(original);

                            // Создаём искусственные варианты
                            // только обучающих оригиналов.
                            for (
                                int j = 0;
                                j < AugmentationCount;
                                j++)
                            {
                                using (
                                    Bitmap augmented =
                                        Augment(bitmap, random)
                                )
                                {
                                    Item item =
                                        CreateItem(augmented, y);

                                    if (item != null)
                                    {
                                        trainingSamples.Add(item);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }


        // 13. ЗАПУСК ОБУЧЕНИЯ


        private async Task Train()
        {
            if (busy)
            {
                return;
            }

            busy = true;

            train.Enabled = false;

            save.Enabled = false;

            recognize.Enabled = false;

            report.Text = "Обучение нейронных сетей...";

            try
            {
                // Обучение выполняется в отдельном потоке.
                string result = await Task.Run(() => Fit());

                report.Text = result;
            }
            catch (Exception exception)
            {
                report.Text =
                    "Ошибка обучения:\r\n" +
                    exception.Message;
            }
            finally
            {
                busy = false;

                train.Enabled = true;

                save.Enabled = true;

                recognize.Enabled = true;
            }
        }



        // 14. ИНИЦИАЛИЗАЦИЯ БИБЛИОТЕЧНОЙ НЕЙРОСЕТИ

        private static void InitializeLibraryWeights(
            ActivationNetwork network)
        {
            var random = new Random(42);

            // Устанавливаем начальные веса аналогично
            // самописной нейронной сети.
            foreach (var layer in network.Layers)
            {
                foreach (var neuron in layer.Neurons)
                {
                    var activationNeuron =
                        (ActivationNeuron)neuron;

                    for (
                        int j = 0;
                        j < activationNeuron.Weights.Length;
                        j++)
                    {
                        activationNeuron.Weights[j] =
                            (random.NextDouble() - 0.5) * 0.8;
                    }

                    // Начальное смещение равно нулю.
                    activationNeuron.Threshold = 0;
                }
            }
        }


 
        // 15. ОБУЧЕНИЕ ДВУХ НЕЙРОННЫХ СЕТЕЙ


        private string Fit()
        {
            var random = new Random(42);

            var trainingSamples = new List<Item>();

            var testingSamples = new List<Item>();

            PrepareDataset(
                trainingSamples,
                testingSamples,
                random
            );

            // Создаём самописную нейронную сеть.
            var customNetwork = new StudentNetwork(
                InputCount,
                HiddenCount,
                OutputCount
            );

            // Создаём библиотечную нейронную сеть.
            var lib = new ActivationNetwork(
                new SigmoidFunction(1),
                InputCount,
                HiddenCount,
                OutputCount
            );

            // Одинаковая начальная инициализация весов.
            InitializeLibraryWeights(lib);

            // Метод обратного распространения ошибки.
            var teacher = new BackPropagationLearning(lib)
            {
                LearningRate = LearningRate,
                Momentum = 0
            };

            var customLog = new StringBuilder();

            var libraryLog = new StringBuilder();


            // ------------------------------------------------
            // Обучение самописной сети.
            // ------------------------------------------------

            var customSamples =
                new List<Item>(trainingSamples);

            var customRandom = new Random(100);

            var stopwatch = Stopwatch.StartNew();

            for (int epoch = 0; epoch < EpochCount; epoch++)
            {
                Shuffle(customSamples, customRandom);

                foreach (Item sample in customSamples)
                {
                    customNetwork.Learn(
                        sample.X,
                        Target(sample.Y),
                        LearningRate
                    );
                }

                if ((epoch + 1) % 100 == 0)
                {
                    double error = 0;

                    foreach (Item sample in trainingSamples)
                    {
                        error += MeanSquaredError(
                            customNetwork.Compute(sample.X),
                            Target(sample.Y)
                        );
                    }

                    error /= trainingSamples.Count;

                    customLog.AppendLine(
                        $"Эпоха {epoch + 1}: " +
                        $"ошибка {error:F5}"
                    );
                }
            }

            stopwatch.Stop();

            double customTime =
                stopwatch.Elapsed.TotalSeconds;


            // ------------------------------------------------
            // Обучение библиотечной сети.
            // ------------------------------------------------

            var librarySamples =
                new List<Item>(trainingSamples);

            var libraryRandom = new Random(100);

            stopwatch.Restart();

            for (int epoch = 0; epoch < EpochCount; epoch++)
            {
                Shuffle(librarySamples, libraryRandom);

                foreach (Item sample in librarySamples)
                {
                    teacher.Run(
                        sample.X,
                        Target(sample.Y)
                    );
                }

                if ((epoch + 1) % 100 == 0)
                {
                    double error = 0;

                    foreach (Item sample in trainingSamples)
                    {
                        error += MeanSquaredError(
                            lib.Compute(sample.X),
                            Target(sample.Y)
                        );
                    }

                    error /= trainingSamples.Count;

                    libraryLog.AppendLine(
                        $"Эпоха {epoch + 1}: " +
                        $"ошибка {error:F5}"
                    );
                }
            }

            stopwatch.Stop();

            double libraryTime =
                stopwatch.Elapsed.TotalSeconds;


            // ------------------------------------------------
            // Проверка точности на тестовой выборке.
            // ------------------------------------------------

            int customCorrect = 0;

            int libraryCorrect = 0;

            var testLog = new StringBuilder();

            foreach (Item sample in testingSamples)
            {
                int customAnswer = Arg(
                    customNetwork.Compute(sample.X)
                );

                int libraryAnswer = Arg(
                    lib.Compute(sample.X)
                );

                if (customAnswer == sample.Y)
                {
                    customCorrect++;
                }

                if (libraryAnswer == sample.Y)
                {
                    libraryCorrect++;
                }

                string customMark =
                    customAnswer == sample.Y ? "+" : "-";

                string libraryMark =
                    libraryAnswer == sample.Y ? "+" : "-";

                testLog.AppendLine(
                    $"{Names[sample.Y],-12} " +
                    $"{Names[customAnswer],-12} " +
                    $"{customMark,-3} " +
                    $"{Names[libraryAnswer],-12} " +
                    libraryMark
                );
            }

            double customAccuracy =
                100.0 * customCorrect / testingSamples.Count;

            double libraryAccuracy =
                100.0 * libraryCorrect / testingSamples.Count;

            // Сохраняем обученные сети в памяти.
            custom = customNetwork;

            library = lib;


            // ------------------------------------------------
            // Формирование отчёта.
            // ------------------------------------------------

            var result = new StringBuilder();

            result.AppendLine("ОБУЧЕНИЕ ЗАВЕРШЕНО");

            result.AppendLine();

            result.AppendLine(
                $"Обучающая выборка: {trainingSamples.Count}"
            );

            result.AppendLine(
                $"Тестовая выборка: {testingSamples.Count}"
            );

            result.AppendLine(
                $"Архитектура сети: " +
                $"{InputCount} - {HiddenCount} - {OutputCount}"
            );

            result.AppendLine(
                $"Количество эпох: {EpochCount}"
            );

            result.AppendLine(
                $"Скорость обучения: {LearningRate}"
            );

            result.AppendLine();

            result.AppendLine("САМОПИСНАЯ НЕЙРОННАЯ СЕТЬ");

            result.AppendLine(
                $"Точность: {customAccuracy:F1}%"
            );

            result.AppendLine(
                $"Правильных ответов: " +
                $"{customCorrect}/{testingSamples.Count}"
            );

            result.AppendLine(
                $"Время обучения: {customTime:F2} с"
            );

            result.AppendLine();

            result.AppendLine("БИБЛИОТЕЧНАЯ СЕТЬ AFORGE");

            result.AppendLine(
                $"Точность: {libraryAccuracy:F1}%"
            );

            result.AppendLine(
                $"Правильных ответов: " +
                $"{libraryCorrect}/{testingSamples.Count}"
            );

            result.AppendLine(
                $"Время обучения: {libraryTime:F2} с"
            );

            result.AppendLine();

            result.AppendLine(
                "ИСТОРИЯ ОБУЧЕНИЯ САМОПИСНОЙ СЕТИ"
            );

            result.Append(customLog);

            result.AppendLine();

            result.AppendLine(
                "ИСТОРИЯ ОБУЧЕНИЯ AFORGE"
            );

            result.Append(libraryLog);

            result.AppendLine();

            result.AppendLine("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ");

            result.AppendLine(
                "Правильно     Самописная      AForge"
            );

            result.AppendLine(
                "--------------------------------------------"
            );

            result.Append(testLog);

            return result.ToString();
        }


        // ====================================================
        // 16. РАСПОЗНАВАНИЕ НОВОГО СИМВОЛА
        // ====================================================

        private void Recognize()
        {
            if (custom == null || library == null)
            {
                MessageBox.Show("Сначала обучите сети");

                return;
            }

            using (Bitmap frame = Frame())
            {
                if (frame == null)
                {
                    MessageBox.Show(
                        "Сначала включите камеру"
                    );

                    return;
                }

                Bitmap processedImage;
                int componentCount;

                double[] features =
                    NeuralNetworkService.Process(
                        frame,
                        out processedImage,
                        out componentCount
                    );

                SetImage(processed, processedImage);

                if (features == null)
                {
                    MessageBox.Show(
                        "Не удалось выделить корректный образ.\n" +
                        "Компонентов: " + componentCount
                    );

                    return;
                }

                // Получаем ответы обеих нейронных сетей.
                double[] customOutput =
                    custom.Compute(features);

                double[] libraryOutput =
                    library.Compute(features);

                // Выбираем классы с максимальным выходом.
                int customClass = Arg(customOutput);

                int libraryClass = Arg(libraryOutput);

                var result = new StringBuilder();

                result.AppendLine();

                result.AppendLine(
                    "========================================"
                );

                result.AppendLine(
                    "РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ"
                );

                result.AppendLine(
                    "========================================"
                );

                result.AppendLine(
                    "Найдено компонентов: " + componentCount
                );

                result.AppendLine();

                result.AppendLine(
                    "Самописная сеть: " + Names[customClass]
                );

                result.AppendLine(
                    "Библиотечная сеть: " + Names[libraryClass]
                );

                result.AppendLine();

                if (customClass == libraryClass)
                {
                    result.AppendLine(
                        "Результаты двух сетей совпадают."
                    );
                }
                else
                {
                    result.AppendLine(
                        "Результаты двух сетей различаются."
                    );
                }

                result.AppendLine();

                // Вывод всех входных признаков.
                result.AppendLine("ВХОДНЫЕ СЕНСОРЫ");

                for (int i = 0; i < features.Length; i++)
                {
                    result.AppendLine(
                        $"Сенсор {i + 1}: {features[i]:F3}"
                    );
                }

                result.AppendLine();

                // Вывод значений всех выходных нейронов.
                result.AppendLine("ВЫХОДЫ НЕЙРОННЫХ СЕТЕЙ");

                result.AppendLine(
                    "Класс        Самописная     AForge"
                );

                result.AppendLine(
                    "----------------------------------------"
                );

                for (int i = 0; i < OutputCount; i++)
                {
                    result.AppendLine(
                        $"{Names[i],-12} " +
                        $"{customOutput[i],-14:F3} " +
                        $"{libraryOutput[i]:F3}"
                    );
                }

                report.AppendText(result.ToString());
            }
        }
    }
}
