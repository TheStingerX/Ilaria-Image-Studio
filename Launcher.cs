using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Ilaria Image Studio")]
[assembly: AssemblyDescription("Ilaria Image Studio")]
[assembly: AssemblyProduct("Ilaria Image Studio")]

class Launcher
{
    [STAThread]
    static void Main()
    {
        try
        {
            string appDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "App");
            ProcessStartInfo info = new ProcessStartInfo(Path.Combine(appDir, "Start Ilaria Image Studio.cmd"));
            info.WorkingDirectory = appDir;
            info.UseShellExecute = true;
            info.WindowStyle = ProcessWindowStyle.Minimized;
            Process.Start(info);
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Ilaria Image Studio");
        }
    }
}
