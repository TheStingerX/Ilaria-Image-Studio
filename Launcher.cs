using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
class Launcher {
    [STAThread] static void Main() {
        try {
            string app = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "App");
            Process.Start(new ProcessStartInfo(Path.Combine(app, "Start Ilaria Image Upscaler.cmd")) { WorkingDirectory = app, UseShellExecute = true, WindowStyle = ProcessWindowStyle.Minimized });
        } catch (Exception e) { MessageBox.Show(e.Message, "Ilaria Image Upscaler"); }
    }
}
